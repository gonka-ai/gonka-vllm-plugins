"""``vllm.general_plugins`` entry point for the gonka-poc package.

Registration is declared in ``pyproject.toml``:

    [project.entry-points."vllm.general_plugins"]
    gonka_poc = "gonka_poc.plugin:register"

vLLM 0.23.0 calls :func:`register` in every process that touches the model
class: process0, the V1 engine-core process, every worker process, and the
registry inspection subprocess. The function MUST therefore be:

  * re-entrant (idempotent across multiple calls in one process),
  * cheap (no CUDA init, no big imports at module scope),
  * exception-safe (vllm.plugins.load_general_plugins swallows exceptions
    but logs them at exception level -- we still want to avoid crashing).

Verified call sites (vllm 0.23.0):
  - vllm/engine/arg_utils.py:747   (sync engine startup)
  - vllm/v1/engine/core.py:109     (V1 engine-core process)
  - vllm/v1/worker/worker_base.py:247   (every worker process)
  - vllm/model_executor/models/registry.py:1411   (inspection subprocess)
"""
from __future__ import annotations

import logging

logger = logging.getLogger("gonka_poc.plugin")

_registered: bool = False


def register() -> None:
    """vllm.general_plugins entry point. Idempotent.

    Routes ``gonka_poc.*`` log records through vLLM's handler.

    The PoC API routes are registered by the engine itself, in
    ``vllm.entrypoints.openai.api_server.build_app``; the plugin does not
    wrap or patch that function.
    """
    global _registered
    if _registered:
        return

    _adopt_vllm_logging()

    _registered = True


def _adopt_vllm_logging() -> None:
    """Route every ``gonka_poc.*`` record through vLLM's log handler.

    vLLM's logging config covers only the ``vllm`` namespace, so plugin
    records propagate to the root logger, which has no handler: INFO
    vanishes and WARNING+ comes out bare via ``logging.lastResort``.

    When vLLM's logger has no handlers the operator disabled
    VLLM_CONFIGURE_LOGGING and owns the logging tree; keep propagating to
    root rather than second-guessing their setup.
    """
    vllm_logger = logging.getLogger("vllm")
    if not vllm_logger.handlers:
        return
    pkg_logger = logging.getLogger("gonka_poc")
    pkg_logger.handlers = list(vllm_logger.handlers)
    pkg_logger.setLevel(vllm_logger.level)
    pkg_logger.propagate = False


__all__ = ["register"]
