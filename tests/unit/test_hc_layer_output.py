"""``PoCLayerWrapper`` on a layer with a delayed hyper-connection combine.

Qwen4 layers return ``(streams [n, hc*H], pending block output, injection
logits)``; the layer output is formed later by the combine. Reflecting the
pieces must equal reflecting the combined output.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
import torch  # noqa: E402

from gonka_poc.mixed.native import PoCLayerWrapper, _reflect_torch  # noqa: E402

N, HC, H = 5, 4, 16


@dataclass(slots=True)
class GatedOut:
    routed: torch.Tensor
    shared: torch.Tensor
    shared_gate: torch.Tensor


def _combine(streams, block, injection):
    if isinstance(block, GatedOut):
        block = block.routed + torch.sigmoid(block.shared_gate) * block.shared
    w = 2.0 * torch.sigmoid(injection / HC)
    return (streams.view(N, HC, H) + block[:, None, :] * w[:, :, None]).reshape(N, HC * H)


def _wrapper(out):
    table = torch.zeros(3, H, dtype=torch.float64)
    table[1:] = torch.nn.functional.normalize(
        torch.randn(2, H, dtype=torch.float64), dim=-1)
    row_group = torch.tensor([1, 0, 2, 1, 0])
    mask = torch.tensor([True, False, True, True, False])
    w = PoCLayerWrapper(torch.nn.Identity(), table, row_group, mask)
    w._st = SimpleNamespace(fused=False)
    w._inner_call = lambda: out
    return w, table[row_group], mask


@pytest.mark.parametrize("gated", [True, False])
def test_reflected_pieces_equal_reflected_combine(gated):
    torch.manual_seed(0)
    streams = torch.randn(N, HC * H, dtype=torch.float64)
    injection = torch.randn(N, HC, dtype=torch.float64)
    block = torch.randn(N, H, dtype=torch.float64)
    if gated:
        block = GatedOut(block, torch.randn(N, H, dtype=torch.float64),
                         torch.randn(N, 1, dtype=torch.float64))
    w, v, mask = _wrapper((streams, block, injection))

    got_streams, got_block, got_injection = w.forward()

    assert got_injection is injection
    assert got_streams.shape == streams.shape
    if gated:
        assert got_block.shared_gate is block.shared_gate
    want = _reflect_torch(
        _combine(streams, block, injection).view(N, HC, H),
        v[:, None, :], mask[:, None, None]).reshape(N, HC * H)
    torch.testing.assert_close(_combine(got_streams, got_block, injection), want)
    chat = ~mask
    torch.testing.assert_close(got_streams[chat], streams[chat], rtol=0, atol=0)


def test_plain_hidden_and_residual_unchanged():
    torch.manual_seed(0)
    hidden = torch.randn(N, H, dtype=torch.float64)
    residual = torch.randn(N, H, dtype=torch.float64)
    w, v, mask = _wrapper((hidden, residual))
    got_hidden, got_residual = w.forward()
    torch.testing.assert_close(got_hidden, _reflect_torch(hidden, v, mask[:, None]))
    torch.testing.assert_close(got_residual, _reflect_torch(residual, v, mask[:, None]))
