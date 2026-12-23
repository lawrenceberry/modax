"""The names device code is written in, for the target modax compiles for.

A package that compiles device functions of its own beside modax's kernels
(a right-hand side built from generated source, with scratch arrays) names
``cuda.jit``, ``cuda.local.array`` and the numba types. Taken from here they
are numba-cuda-mlir's own on the CUDA target and plain-numba stand-ins on the
CPU target, so one source serves both:

.. code-block:: python

    from modax.device import cuda, types

    @cuda.jit(device=True)
    def helper(y, out):
        scratch = cuda.local.array(8, types.float64)
        ...

``target`` is ``"cuda"``, ``"hip"`` or ``"cpu"``, decided when modax is
imported: ``"cpu"`` where numba-cuda-mlir or numba-enzyme is not installed,
or with ``MODAX_TARGET=cpu``, and ``"hip"`` (AMD GPUs, where the names are
``numba.hip``'s) with ``MODAX_TARGET=hip``. :func:`available` says whether a solve can run here,
and :func:`real_type` gives the numba type of a real in the precision in
force (:func:`modax.set_precision`).
"""

from __future__ import annotations

from modax import _precision
from modax._target import TARGET as target
from modax._target import available, consteval, cuda, types

__all__ = ["available", "consteval", "cuda", "real_type", "target", "types"]


def real_type():
    """The numba type of a real in the precision in force: ``types.float64``, or ``types.float32`` in single."""
    return _precision.REAL_T
