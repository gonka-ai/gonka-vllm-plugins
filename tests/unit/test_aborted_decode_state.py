"""An aborted decode-PoC row gives its per-nonce state back.

``extract()`` frees a row when it emits its artifact. A row aborted before that
never emits, so ``pre_step()`` has to free it when the scheduler reports it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")  # the bridge imports vllm.logger

from gonka_poc.mixed.bridge import PoCRunnerBridge  # noqa: E402
from gonka_poc.mixed.runtime import get_decode_manager  # noqa: E402

SEQ_LEN = 16


def _new(req_id, nonce):
    params = SimpleNamespace(
        nonce=nonce, max_tokens=8, seq_len=SEQ_LEN, enforced_k_steps=None)
    return SimpleNamespace(req_id=req_id, poc_params=params, num_computed_tokens=0)


def _step(new=(), cached=(), finished=()):
    return SimpleNamespace(
        scheduled_new_reqs=list(new),
        finished_req_ids=set(finished),
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(cached), num_computed_tokens=[SEQ_LEN] * len(cached)))


@pytest.fixture
def bridge():
    bridge = PoCRunnerBridge(SimpleNamespace())
    assert bridge.pre_step(_step(new=[_new("a", 1), _new("b", 2)])) is True
    return bridge


def test_aborted_row_is_freed_while_others_go_on(bridge):
    manager = get_decode_manager(bridge.runner)

    assert bridge.pre_step(_step(cached=["b"], finished=["a"])) is True

    assert manager.get("a") is None
    assert manager.get("b").step == 0
    assert manager.get("b").nonce == 2


def test_all_rows_aborted_leaves_no_state(bridge):
    manager = get_decode_manager(bridge.runner)

    assert bridge.pre_step(_step(finished=["a", "b"])) is False

    assert manager.get("a") is None
    assert manager.get("b") is None
    assert bridge.mixed_active() is False
