"""A mining round must abort every in-flight request, with one engine call.

``output_processor.request_states`` is keyed by internal request ids.
``AsyncLLM.abort(ids)`` without ``internal=True`` treats them as external ids,
finds nothing and aborts nothing, with no error. One call per id made
``/init/generate`` wait ~30 s with ~1500 requests in flight.
"""

import asyncio

from gonka_poc._compat.v0_36 import abort_all_requests


class _FakeAsyncLLM:
    """Resolves ids as AsyncLLM.abort does."""

    def __init__(self, external_to_internal):
        self.external_req_ids = external_to_internal
        self.request_states = {
            i: object() for ids in external_to_internal.values() for i in ids
        }
        self.output_processor = self
        self.aborted = []
        self.calls = 0

    async def abort(self, request_id, internal=False):
        self.calls += 1
        for rid in request_id:
            if internal:
                self.aborted += [rid] if rid in self.request_states else []
            else:
                self.aborted += self.external_req_ids.get(rid, [])


def test_all_in_flight_requests_are_aborted_in_one_call():
    client = _FakeAsyncLLM({"ext-1": ["int-1a", "int-1b"], "ext-2": ["int-2a"]})

    assert asyncio.run(abort_all_requests(client)) == 3
    assert client.aborted == ["int-1a", "int-1b", "int-2a"]
    assert client.calls == 1
