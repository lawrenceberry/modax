"""Experiment: make the kernel compiler type everything real as float32.

Python float constants and NumPy float64 scalars are typed float32, and an
integer meeting a float32 converts to float32 instead of promoting both to
float64. Imported before any kernel is compiled.
"""

import numpy as np
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.typeconv.rules import default_type_manager as tm
from numba_cuda_mlir.numba_cuda.typing.typeof import typeof_impl

REAL = types.float32
NP_REAL = np.float32


@typeof_impl.register(float)  # ty: ignore[unresolved-attribute]
def _typeof_float(val, c):
    return REAL


@typeof_impl.register(np.float64)  # ty: ignore[unresolved-attribute]
def _typeof_np_float64(val, c):
    return REAL


for integer in (
    types.int8,
    types.int16,
    types.int32,
    types.int64,
    types.uint8,
    types.uint16,
    types.uint32,
    types.uint64,
    types.boolean,
):
    tm.set_safe_convert(integer, types.float32)
    tm.set_unsafe_convert(integer, types.float64)


def _retarget_integer_results():
    """Integer-only operations that return float64 (``i / n``, ``math.sqrt(i)``, ``float(i)``) return float32."""

    import importlib

    from numba_cuda_mlir.numba_cuda.typing import templates

    count = 0
    for name in ("typing.builtins", "typing.mathdecl", "cudamath"):
        module = importlib.import_module("numba_cuda_mlir.numba_cuda." + name)
        for obj in vars(module).values():
            cases = getattr(obj, "cases", None) if isinstance(obj, type) else None
            if not cases:
                continue
            new = []
            for sig in cases:
                if sig.return_type == types.float64 and types.float64 not in sig.args:
                    sig = templates.signature(types.float32, *sig.args)
                    count += 1
                new.append(sig)
            obj.cases = new
    builtins = importlib.import_module("numba_cuda_mlir.numba_cuda.typing.builtins")
    original = builtins.Float.generic

    def generic(self, args, kws):
        sig = original(self, args, kws)
        if (
            sig is not None
            and sig.return_type == types.float64
            and sig.args[0] != types.float64
        ):
            sig = templates.signature(types.float32, *sig.args)
        return sig

    builtins.Float.generic = generic
    return count


RETARGETED = _retarget_integer_results()


def _unify_to_single():
    """A float32 and an integer unify to float32 (``min(x, 2)``, a variable assigned both)."""

    from numba_cuda_mlir.numba_cuda.typing.context import BaseContext

    original = BaseContext.unify_pairs

    def unify_pairs(self, first, second):
        out = original(self, first, second)
        if out == types.float64 and types.float64 not in (first, second):
            out = types.float32
        return out

    BaseContext.unify_pairs = unify_pairs


_unify_to_single()


def doubles(dispatcher) -> list[str]:
    """The lines of a compiled kernel's LLVM IR that still mention ``double``."""

    text = dispatcher.inspect_llvm()
    text = text if isinstance(text, str) else "\n".join(map(str, text.values()))
    return [line.strip() for line in text.splitlines() if "double" in line]


def _poison_to_undef():
    """NVVM's LLVM 7 does not parse ``poison``, which newer LLVM leaves in a phi for a path where the value is unused."""

    import re

    from numba_cuda_mlir.numba_cuda.cudadrv import nvvm

    pattern_b, pattern_s = re.compile(rb"\bpoison\b"), re.compile(r"\bpoison\b")

    def clean(arg):
        if isinstance(arg, bytes) and len(arg) > 100:
            return pattern_b.sub(b"undef", arg)
        if isinstance(arg, str) and len(arg) > 100:
            return pattern_s.sub("undef", arg)
        return arg

    for name in ("add_module", "lazy_add_module"):
        original = getattr(nvvm.CompilationUnit, name, None)
        if original is None:
            continue

        def wrapped(self, *args, _original=original, **kwargs):
            return _original(self, *(clean(a) for a in args), **kwargs)

        setattr(nvvm.CompilationUnit, name, wrapped)


_poison_to_undef()
