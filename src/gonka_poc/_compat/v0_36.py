"""Compat shim for vLLM 0.36.

``CommonAttentionMetadata`` only gained the optional
``mamba_prefill_checkpoints``, so every touchpoint is the 0.30 one.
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
