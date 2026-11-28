"""Compile generated straight-line device source into a ``cuda.jit`` function.

The generated kernel emits as source the parts that need literals: the
sparse factorisation and triangular solves, with every slot a literal
(:py:obj:`modax._sparse_direct`), the Jacobian writer, with every colour's
seed row a literal (``modax._rodas5P``), the unrolled stages and the kernel
entry points (:py:obj:`modax._generated`). They all need the same handling
of the text they produce, and this module does it in one place.
"""

from __future__ import annotations

import functools
import hashlib
import linecache
from typing import Mapping, Sequence

from numba_cuda_mlir import cuda
from numba_cuda_mlir.descriptor import MLIRDispatcher

from modax import _precision


def compile_device_source(
    name: str,
    lines: Sequence[str],
    namespace: Mapping[str, object] | None = None,
    inline: str = "always",
) -> MLIRDispatcher:
    """Exec ``lines`` defining ``name`` and return it as a device function.

    The source goes into ``linecache`` under its own filename, so a numba typing
    error inside it points at the offending line. A debugger can read the text
    as ``fn._generated_source``. ``namespace`` supplies the names the generated
    body refers to.

    ``inline="never"`` keeps the function out of numba's and LLVM's inlining.
    numba deep-copies an inlined callee's IR at every call site, which costs
    minutes of build time for a fifty-state right-hand side, while the call
    costs the kernel nothing measurable.
    """
    return cuda.jit(device=True, inline=inline)(exec_source(name, lines, namespace))


@functools.cache
def tuple_store(n: int) -> MLIRDispatcher:
    """``store(values, out, base)``: ``out[base + j] = values[j]`` for a tuple of ``n``, every index a literal.

    A loop indexes the tuple, whose elements sit in registers, at run time,
    and that compiles to a binary search over the elements for each one. On
    a 48-state right-hand side, copied eight times a step, it was a third of
    the kernel's instructions.
    """
    lines = ["def store(values, out, base):"]
    lines += [f"    out[base + {j}] = values[{j}]" for j in range(n)]
    return compile_device_source("store", lines)


def exec_source(
    name: str, lines: Sequence[str], namespace: Mapping[str, object] | None = None
):
    """Exec ``lines`` defining ``name`` and return the plain Python function.

    The source goes into ``linecache`` under a name made from its digest, the
    same in every process, as :func:`compile_device_source` describes.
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
