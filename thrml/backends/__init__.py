from .base import SamplingBackend as SamplingBackend
from .jax import JaxBackend as JaxBackend
from .packed import PackedIsingBackend as PackedIsingBackend


def _resolve_backend(backend: SamplingBackend | None) -> SamplingBackend:
    return JaxBackend() if backend is None else backend
