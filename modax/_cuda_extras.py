"""Lowerings numba-cuda-mlir lacks, registered once on import.

``cuda.threadfence()`` types but has no lowering, and the LLVM 7 translation
the compiler uses below Blackwell rejects ``llvm.fence``. The device-wide
memory barrier goes in as PTX instead, ``membar.gl``, with a memory clobber
so that no load or store moves across it.
"""

from __future__ import annotations

from numba_cuda_mlir._mlir.dialects import llvm
from numba_cuda_mlir.lowering.cuda import cuda_stubs, lower


@lower(cuda_stubs.threadfence)
def _threadfence(builder, target, args, kwargs):
    llvm.inline_asm(None, [], "membar.gl;", "~{memory}", has_side_effects=True)
    builder.store_var(target, None)
