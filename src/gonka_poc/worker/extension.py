"""The class MLNode names in ``--worker-extension-cls``.

It holds no methods: decode PoC runs in the engine's own scheduler and model
runner, not over ``collective_rpc``. The class stays so that the flag, which
MLNode adds to every launch, still resolves.
"""


class PoCWorkerExtension:
    """Empty mixin for the vLLM worker."""


__all__ = ["PoCWorkerExtension"]
