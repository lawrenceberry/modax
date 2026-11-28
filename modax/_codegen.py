"""Literal indices without generated source: ``consteval`` unrolling, and the kernel entry points.

The kernel needs literals in many places: the sparse factorisation and
triangular solves with every slot a literal (:py:obj:`modax._sparse_direct`),
the Jacobian writer with every colour's seed row a literal
(``modax._rodas5P``), the unrolled stages and the stage advances
(:py:obj:`modax._generated`). Each is a closure that unrolls its loops with
numba-cuda-mlir's ``consteval``: ``for j in consteval(range(n))`` copies the
body once per value with ``j`` a literal, and ``consteval(x)`` makes a value
of the closure a constant. The code is what a generated source with the same
literals compiles to. :py:obj:`modax._compile_once` makes numba's inliner
apply it to an inlined callee too.

What ``consteval`` cannot make is a parameter list, so the kernel entry
points, whose arguments depend on the system or on the number of blocks,
are still source, and :func:`exec_source` handles that text.
"""

from __future__ import annotations

import functools
import hashlib
import linecache
from typing import Mapping, Sequence

from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda.experimental import consteval
from numba_cuda_mlir.descriptor import MLIRDispatcher

from modax import _precision


@functools.cache
def tuple_store(n: int) -> MLIRDispatcher:
    """``store(values, out, base)``: ``out[base + j] = values[j]`` for a tuple of ``n``, every index a literal.

    A loop indexes the tuple, whose elements sit in registers, at run time,
    and that compiles to a binary search over the elements for each one. On
    a 48-state right-hand side, copied eight times a step, it was a third of
    the kernel's instructions.
    """

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def store(values, out, base):
        for j in consteval(range(n)):
            out[base + j] = values[j]

    return store


def exec_source(
    name: str, lines: Sequence[str], namespace: Mapping[str, object] | None = None
):
    """Exec ``lines`` defining ``name`` and return the plain Python function.

    The source goes into ``linecache`` under a name made from its digest, the
    same in every process, so a numba typing error inside it points at the
    offending line. A debugger can read the text as ``fn._generated_source``.
    """
    source = "\n".join(lines) + "\n"
    # named by the source's digest, so that the name is the same in every process
    filename = (
        f"<modax generated {name} {hashlib.sha256(source.encode()).hexdigest()[:12]}>"
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope: dict[str, object] = {}
    exec(compile(source, filename, "exec"), _precision.namespace(namespace), scope)  # noqa: S102
    generated = scope[name]
    generated._generated_source = source  # ty: ignore[unresolved-attribute]
    return generated
