"""gonka-poc: out-of-tree vLLM plugin for Gonka Proof-of-Compute (PoC v2).

This package ships as a standalone pip-installable plugin that targets a vllm
0.36 build carrying the PoC engine seams. It runs the DECODE scheme only, on
the V2 model runner:

1. The scheduler and the model runner call :mod:`gonka_poc.mixed`.
2. ``vllm.general_plugins`` entry point (:func:`gonka_poc.plugin.register`)
   adopts vLLM's logging.

The PoC HTTP routes are registered by the engine itself, in
``vllm.entrypoints.openai.api_server.build_app`` -- the server is started with
the stock ``vllm serve`` / ``vllm.entrypoints.openai.api_server`` entry point.

The fork-residual changes (sampler-stack + structured-output) are NOT shipped
here -- see ``MIGRATION_FROM_FORK.md`` for the disposition of every commit
from the source branch.
"""

# Single source of truth for the version is pyproject.toml; derive it so a
# version bump cannot leave a stale literal behind.
try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("gonka-poc")
except Exception:  # pragma: no cover - not installed (e.g. source checkout)
    __version__ = "unknown"
