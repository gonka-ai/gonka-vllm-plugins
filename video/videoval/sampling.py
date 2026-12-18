"""The deterministic parts of flow-matching sampling that executor and validator must share:
the noise of a request, the sigma grid, the Euler step and its inverse."""
import hashlib

import numpy as np


def request_seed(request_id: str, seed: int) -> bytes:
    return hashlib.sha256(f"videoval/noise/{request_id}/{seed}".encode()).digest()


def initial_noise(seed: bytes, shape) -> np.ndarray:
    """Standard normal float32 noise from SHAKE-256 and Box-Muller. It does not depend on the
    torch generator or the GPU; two machines can differ only in the last bit of a few values."""
    n = int(np.prod(shape))
    pairs = (n + 1) // 2
    raw = np.frombuffer(hashlib.shake_256(b"videoval/x0" + seed).digest(8 * pairs), dtype="<u4")
    u1 = (raw[:pairs].astype(np.float64) + 1.0) / 2.0 ** 32
    u2 = raw[pairs:].astype(np.float64) / 2.0 ** 32
    r, a = np.sqrt(-2.0 * np.log(u1)), 2.0 * np.pi * u2
    return np.concatenate([r * np.cos(a), r * np.sin(a)])[:n].astype(np.float32).reshape(shape)


def sigmas(steps: int, shift: float) -> np.ndarray:
    s = np.linspace(1.0, 0.0, steps + 1)
    return shift * s / (1.0 + (shift - 1.0) * s)


def _delta(sigma_from, sigma_to) -> float:
    return float(np.float32(sigma_to - sigma_from))


def euler_step(x, v, sigma_from, sigma_to):
    return x + _delta(sigma_from, sigma_to) * v


def velocity_between(x_from, x_to, sigma_from, sigma_to):
    """The velocity an Euler step used, recovered from the latents before and after it."""
    return (x_to - x_from) / _delta(sigma_from, sigma_to)
