"""Compat shim for vLLM 0.33 dev (upstream b46907cce0, 0.33.0rc1.dev1018).

``CommonAttentionMetadata`` only dropped ``replayssm_decode_base_cpu``, which
the 0.30 builder never passes, so every touchpoint is the 0.30 one.
"""

from __future__ import annotations

from gonka_poc._compat.v0_30 import (
    abort_all_requests,
    borrow_poc_blocks,
    build_attn_metadata_per_group,
    build_common_attention_metadata,
    get_kv_cache_pool,
    install_engine_core_poc_methods,
    return_poc_blocks,
)

__all__ = [
    "build_common_attention_metadata",
    "build_attn_metadata_per_group",
    "get_kv_cache_pool",
    "abort_all_requests",
    "install_engine_core_poc_methods",
    "borrow_poc_blocks",
    "return_poc_blocks",
]
