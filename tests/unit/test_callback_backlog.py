"""Mining callbacks on a link too slow for the backlog that piles up while one fails."""
import asyncio
import time

import pytest

pytest.importorskip("vllm")

from gonka_poc.poc import callbacks
from gonka_poc.poc.data import Artifact


def _deliver(monkeypatch, buffered, fits, *, send_time=0.0, max_retries=10):
    """Run the sender until its buffer is empty (or 3 s pass); return the batch sizes it
    tried and the nonces that arrived. A callback with more than `fits` artifacts fails."""
    monkeypatch.setattr(callbacks, "POC_CALLBACK_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(callbacks, "POC_CALLBACK_RETRY_BACKOFF_SEC", 0.0)
    monkeypatch.setattr(callbacks, "POC_CALLBACK_TIMEOUT_SEC", 0.1)
    monkeypatch.setattr(callbacks, "POC_CALLBACK_MAX_RETRIES", max_retries)
    tried, arrived = [], []

    async def run():
        stop = asyncio.Event()
        sender = callbacks.CallbackSender("http://node", stop)

        async def send(session, payload, attempt=1):
            nonces = [a["nonce"] for a in payload["artifacts"]]
            tried.append(len(nonces))
            await asyncio.sleep(send_time)
            if len(nonces) > fits:
                return False
            arrived.extend(nonces)
            return True

        sender._send_callback = send
        sender.add_artifacts([Artifact(i, "AAAA") for i in range(buffered)], {"block_height": 1})
        task = asyncio.create_task(sender.run())
        deadline = time.monotonic() + 3
        while (sender._buffer or sender._pending) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        stop.set()
        await task

    asyncio.run(run())
    return tried, arrived


def test_backlog_larger_than_the_link_can_take_is_delivered(monkeypatch):
    tried, arrived = _deliver(monkeypatch, buffered=1000, fits=300)
    assert arrived == list(range(1000))
    assert tried[:3] == [1000, 500, 250]


def test_healthy_link_sends_everything_buffered_at_once(monkeypatch):
    tried, arrived = _deliver(monkeypatch, buffered=1000, fits=1000)
    assert tried == [1000]
    assert arrived == list(range(1000))


def test_batch_does_not_grow_when_the_last_one_took_half_the_timeout(monkeypatch):
    tried, arrived = _deliver(monkeypatch, buffered=1000, fits=300, send_time=0.06)
    assert tried == [1000, 500, 250, 250, 250, 250]
    assert arrived == list(range(1000))


def test_giving_up_drops_only_the_batch_that_kept_failing(monkeypatch):
    _, arrived = _deliver(monkeypatch, buffered=1000, fits=300, max_retries=2)
    # 1000 fails, 500 fails and is dropped, the rest goes out at the reduced size.
    assert arrived == list(range(500, 1000))
