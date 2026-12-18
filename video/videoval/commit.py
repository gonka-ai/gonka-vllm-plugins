"""Commitment to the latents of one generation.

The executor hashes the latent before every step, and the final one, into a Merkle tree and
publishes the root. Later it opens single latents with their proofs; the store keeps them on disk
until then.
"""
import hashlib
import json
import os
import shutil
import struct
import time
from dataclasses import dataclass

import numpy as np

EMPTY = hashlib.sha256(b"\x02").digest()


def leaf_hash(index: int, latent: np.ndarray) -> bytes:
    data = np.ascontiguousarray(latent, dtype="<f4")
    h = hashlib.sha256(b"\x00" + struct.pack(">I", index))
    h.update(data.reshape(-1).view(np.uint8))
    return h.digest()


def _node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _levels(leaves):
    size = 1
    while size < len(leaves):
        size *= 2
    level = list(leaves) + [EMPTY] * (size - len(leaves))
    levels = [level]
    while len(level) > 1:
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        levels.append(level)
    return levels


def merkle_root(leaves) -> bytes:
    return _levels(leaves)[-1][0]


def merkle_proof(leaves, index: int) -> list:
    return [level[(index >> depth) ^ 1] for depth, level in enumerate(_levels(leaves)[:-1])]


def merkle_verify(root: bytes, leaf: bytes, index: int, n_leaves: int, proof) -> bool:
    depth = 0
    while (1 << depth) < n_leaves:
        depth += 1
    if not 0 <= index < n_leaves or len(proof) != depth:
        return False
    h = leaf
    for d, sibling in enumerate(proof):
        h = _node(sibling, h) if (index >> d) & 1 else _node(h, sibling)
    return h == root


@dataclass
class Opening:
    index: int
    latent: np.ndarray
    proof: list


class LatentWriter:
    def __init__(self, path, request_id, shape, leaves):
        os.makedirs(path)                      # one commitment per request: a second one fails
        self.path, self.request_id, self.shape, self.leaves = path, request_id, tuple(shape), leaves
        self.hashes = []
        self.file = open(os.path.join(path, "latents.f32"), "wb")

    def append(self, latent: np.ndarray):
        data = np.ascontiguousarray(latent, dtype="<f4").reshape(self.shape)
        self.hashes.append(leaf_hash(len(self.hashes), data))
        self.file.write(data.reshape(-1).view(np.uint8))

    def finish(self, video: bytes = b"", meta: dict = None) -> dict:
        if len(self.hashes) != self.leaves:
            raise ValueError(f"{len(self.hashes)} latents written, {self.leaves} expected")
        self.file.close()
        with open(os.path.join(self.path, "leaves.bin"), "wb") as f:
            f.write(b"".join(self.hashes))
        with open(os.path.join(self.path, "video.mp4"), "wb") as f:
            f.write(video)
        commitment = dict(version=1, request_id=self.request_id, root=merkle_root(self.hashes).hex(),
                          leaves=self.leaves, shape=list(self.shape),
                          video_sha256=hashlib.sha256(video).hexdigest())
        with open(os.path.join(self.path, "commit.json"), "w") as f:
            json.dump(dict(commitment=commitment, meta=meta or {}), f)
        return commitment


class LatentStore:
    """One directory per request: latents.f32 (float32, all steps), leaves.bin, video.mp4, commit.json."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _dir(self, request_id):
        return os.path.join(self.root, hashlib.sha256(request_id.encode()).hexdigest()[:32])

    def writer(self, request_id, shape, leaves) -> LatentWriter:
        return LatentWriter(self._dir(request_id), request_id, shape, leaves)

    def record(self, request_id) -> dict:
        with open(os.path.join(self._dir(request_id), "commit.json")) as f:
            return json.load(f)

    def commitment(self, request_id) -> dict:
        return self.record(request_id)["commitment"]

    def open(self, request_id, index: int) -> Opening:
        c = self.commitment(request_id)
        if not 0 <= index < c["leaves"]:
            raise IndexError(index)
        path = self._dir(request_id)
        size = int(np.prod(c["shape"]))
        latent = np.fromfile(os.path.join(path, "latents.f32"), dtype="<f4", count=size,
                             offset=index * size * 4).reshape(c["shape"])
        with open(os.path.join(path, "leaves.bin"), "rb") as f:
            raw = f.read()
        hashes = [raw[i:i + 32] for i in range(0, len(raw), 32)]
        return Opening(index, latent, merkle_proof(hashes, index))

    def video(self, request_id) -> bytes:
        with open(os.path.join(self._dir(request_id), "video.mp4"), "rb") as f:
            return f.read()

    def prune(self, max_age_s: float, now: float = None) -> int:
        """Drop requests committed more than max_age_s ago; returns how many."""
        now = time.time() if now is None else now
        dropped = 0
        for name in os.listdir(self.root):
            path = os.path.join(self.root, name)
            marker = os.path.join(path, "commit.json")
            if os.path.exists(marker) and now - os.path.getmtime(marker) > max_age_s:
                shutil.rmtree(path)
                dropped += 1
        return dropped
