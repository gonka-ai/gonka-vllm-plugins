"""Compat shim for vLLM 0.36.

The decode scheme runs inside vLLM's own scheduler and model runner, so the
only private surface left is the list of in-flight requests on ``AsyncLLM``.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def abort_all_requests(engine_client: Any) -> int:
    """Abort every in-flight request before a mining round takes the node.

    ``EngineClient`` has no public list of requests. ``AsyncLLM`` keeps them in
    ``output_processor.request_states`` (vllm/v1/engine/async_llm.py), keyed by
    INTERNAL request id, so ``abort`` needs ``internal=True``: without it the
    ids are not found and nothing is aborted, with no error.

    Returns the number of aborted requests. Never raises: the 503 gate still
    keeps new requests out.
    """
    states = getattr(
        getattr(engine_client, "output_processor", None), "request_states", None)
    if not isinstance(states, dict):
        logger.warning("abort_all_requests: %s has no request_states; "
                       "in-flight requests keep running",
                       type(engine_client).__name__)
        return 0
    request_ids = list(states)
    if not request_ids:
        return 0
    try:
        await engine_client.abort(request_ids, internal=True)
    except Exception as exc:  # noqa: BLE001 -- best effort, never raise
        logger.warning("abort_all_requests: abort(%d ids) failed: %s",
                       len(request_ids), exc)
        return 0
    return len(request_ids)


__all__ = ["abort_all_requests"]
