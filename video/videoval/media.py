"""MP4 encode/decode and frame comparison for the check of the delivered video."""
import os
import tempfile

import numpy as np


def encode_mp4(frames: np.ndarray, fps: int = 16, quality: float = 5.0) -> bytes:
    """frames: uint8 [F, H, W, 3]. Same writer settings as diffusers' export_to_video."""
    import imageio
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v.mp4")
        with imageio.get_writer(path, fps=fps, quality=quality, macro_block_size=16) as w:
            for frame in frames:
                w.append_data(frame)
        with open(path, "rb") as f:
            return f.read()


def decode_mp4(data: bytes) -> np.ndarray:
    import imageio
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v.mp4")
        with open(path, "wb") as f:
            f.write(data)
        return np.stack(imageio.mimread(path, memtest=False))


def psnr(a: np.ndarray, b: np.ndarray) -> list:
    """PSNR in dB per frame of two uint8 videos of the same shape."""
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).reshape(a.shape[0], -1).mean(1)
    return (10.0 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))).tolist()
