"""The precision modax's kernels compute in: double, unless :func:`set_precision` says single.

Single precision halves the memory a trajectory moves and, on consumer GPUs,
runs each floating-point operation many times faster. numba types a Python
float constant and an integer meeting a real as float64, so a kernel given
float32 arrays would still compute in double. :func:`set_precision` therefore
also changes how the kernel compiler types them, for every kernel compiled
after it: the setting is one for the process, made before the first solve.
"""

from __future__ import annotations

import numpy as np
from numba_cuda_mlir.numba_cuda import types as _types

# Read by kernel code at compile time, like ``np.float64`` itself: the NumPy scalar type and the
# numba type of a real.
REAL_NP = np.float64
REAL_T = _types.float64

_single = False
_built = False  # a kernel has been built: the precision can no longer change


def set_precision(precision: str) -> None:
    """Choose the precision of every solve in this process: ``"double"`` (the default) or ``"single"``.

    Call it before the first solve. In single precision ``y0``, ``params``,
    the save times and every output are float32, and the kernel compiler
    types real constants and integers meeting reals as float32, in user
    callbacks too.

    Raises:
        ValueError: ``precision`` is neither name.
        RuntimeError: A kernel was already built in the other precision.
    """
    global _single
    if precision not in ("double", "single"):
        raise ValueError(f"precision is 'double' or 'single', got {precision!r}")
    want = precision == "single"
    if want == _single:
        return
    if _built:
        raise RuntimeError(
            "the precision cannot change after a kernel has been built in this process"
        )
    if not want:
        raise RuntimeError("single precision cannot be undone in this process")
    global REAL_NP, REAL_T
    _install_single_typing()
    _single = True
    REAL_NP, REAL_T = np.float32, _types.float32


def precision() -> str:
    """The precision in force: ``"double"`` or ``"single"``."""
    return "single" if _single else "double"


def is_single() -> bool:
    return _single


def mark_built() -> None:
    """Record that a kernel has been built in the current precision."""
    global _built
    _built = True


def jnp_real():
    """The JAX dtype of a real."""
    import jax.numpy as jnp

    return jnp.float32 if _single else jnp.float64


def namespace(names) -> dict:
    """The names a generated source is compiled with, in the precision in force.

    The source may name ``_precision`` itself, and a real table among the
    names is cast to the precision: a float64 constant array in a single
    precision kernel would bring double arithmetic back in.
    """
    out = dict(names or {})
    out.setdefault("_precision", __import__("modax")._precision)
    if _single:
        for key, value in out.items():
            if isinstance(value, np.ndarray) and value.dtype == np.float64:
                out[key] = value.astype(np.float32)
    return out


def _install_single_typing() -> None:
    """Make the kernel compiler type everything real as float32.

    Python float constants and NumPy float64 scalars are typed float32, and
    an integer meeting a float32 converts to float32 instead of promoting
    both to float64.
    """
    from numba_cuda_mlir.numba_cuda import types
    from numba_cuda_mlir.numba_cuda.typeconv.rules import default_type_manager as tm
    from numba_cuda_mlir.numba_cuda.typing.typeof import typeof_impl

    @typeof_impl.register(float)  # ty: ignore[unresolved-attribute]
    def _typeof_float(val, c):
        return types.float32

    @typeof_impl.register(np.float64)  # ty: ignore[unresolved-attribute]
    def _typeof_np_float64(val, c):
        return types.float32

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
    _retarget_integer_results()
    _unify_to_single()
    _poison_to_undef()


def _retarget_integer_results():
    """Integer-only operations that return float64 (``i / n``, ``math.sqrt(i)``, ``float(i)``) return float32."""

    import importlib

    from numba_cuda_mlir.numba_cuda import types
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


def _unify_to_single():
    """A float32 and an integer unify to float32 (``min(x, 2)``, a variable assigned both)."""

    from numba_cuda_mlir.numba_cuda import types
    from numba_cuda_mlir.numba_cuda.typing.context import BaseContext

    original = BaseContext.unify_pairs

    def unify_pairs(self, first, second):
        out = original(self, first, second)
        if out == types.float64 and types.float64 not in (first, second):
            out = types.float32
        return out

    BaseContext.unify_pairs = unify_pairs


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
