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

from modax._target import CPU_DERIVATIVES, TARGET, install_single_typing
from modax._target import types as _types

# Read by kernel code at compile time, like ``np.float64`` itself: the NumPy scalar type and the
# numba type of a real.
REAL_NP = np.float64
REAL_T = _types.float64

_single = False
_approximate = False  # linked with -prec-div=0 -ftz=1 (:func:`_fast_single_math`)
_built = False  # a kernel has been built: the precision can no longer change


def set_precision(precision: str) -> None:
    """Choose the precision of every solve in this process: ``"double"`` (the default) or ``"single"``.

    Call it before the first solve. In single precision ``y0``, ``params``,
    the save times and every output are float32, the kernel compiler types
    real constants and integers meeting reals as float32, in user callbacks
    too, a float32 division is within 2 ulp instead of exact, and denormals
    flush to zero.

    On the CPU target (:mod:`modax._target`) the states, the steps and the
    error control are float32 too, by the same changes to plain numba's
    typing, with three differences from the device. Enzyme's sweeps
    differentiate in double and round the result
    (:mod:`modax._enzyme_cpu`), an operation on integers only stays double
    (``i / n``, ``math.sqrt(i)``), and a division is IEEE's. Finite
    differences are too coarse in float32, so single precision needs Enzyme
    there. The HIP target is double precision only.

    Raises:
        ValueError: ``precision`` is neither name.
        RuntimeError: A kernel was already built in the other precision.
        NotImplementedError: Single precision on the CPU target with finite
            differences for derivatives, or on the HIP target.
    """
    global _single
    if precision not in ("double", "single"):
        raise ValueError(f"precision is 'double' or 'single', got {precision!r}")
    want = precision == "single"
    if want == _single:
        return
    if want and TARGET == "hip":
        raise NotImplementedError(
            "single precision is not implemented on the HIP target: its "
            "sweeps and kernels are float64"
        )
    if want and TARGET == "cpu" and CPU_DERIVATIVES != "enzyme":
        raise NotImplementedError(
            "single precision on the CPU target needs Enzyme's derivatives: a "
            "finite difference in float32 keeps about three digits"
        )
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
    if TARGET == "cpu":
        install_single_typing()
        return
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
    _fast_single_math()


def _fast_single_math() -> None:
    """Link every kernel with libNVVM's ``-prec-div=0`` and ``-ftz=1``.

    A float32 division is then a reciprocal and a product, within 2 ulp. The
    IEEE division compiles to a range check and a branch to a slow path
    beside the reciprocal, about ten instructions and a convergence barrier,
    and a large kernel can hold a thousand of them. Denormals flush to zero,
    so libdevice's ``exp``, ``log``, ``pow`` and the square root skip their
    denormal paths: they are below 1e-38, far under any tolerance a single
    precision solve runs at. cuda.core spells the options ``false`` and
    ``true``, which libNVVM rejects, so the patch also writes them ``0`` and
    ``1``. It steps aside if either library lacks what it hooks.
    """
    from cuda.core import LinkerOptions
    from numba_cuda_mlir.numba_cuda.cudadrv import driver

    linker = getattr(driver, "_Linker", None)
    if linker is None or not hasattr(linker, "_get_linker_options"):
        return
    if not hasattr(LinkerOptions, "_prepare_nvjitlink_options"):
        return
    get_options = linker._get_linker_options
    prepare = LinkerOptions._prepare_nvjitlink_options

    def _get_linker_options(self, *args, **kwargs):
        options = get_options(self, *args, **kwargs)
        options.prec_div = False
        options.ftz = True
        return options

    def _prepare_nvjitlink_options(self, *args, **kwargs):
        def spelled(option):
            if isinstance(option, bytes):
                return spelled(option.decode()).encode()
            if option.startswith(("-prec-div=", "-ftz=")):
                return option.replace("=false", "=0").replace("=true", "=1")
            return option

        return [spelled(option) for option in prepare(self, *args, **kwargs)]

    linker._get_linker_options = _get_linker_options
    LinkerOptions._prepare_nvjitlink_options = _prepare_nvjitlink_options
    global _approximate
    _approximate = True


def link_options() -> str:
    """What the link adds to a kernel's code beyond its source, for the kernel cache's key."""
    return "prec-div=0 ftz=1" if _approximate else ""


def _retarget_integer_results():
    """Integer-only operations that return float64 (``i / n``, ``math.sqrt(i)``, ``float(i)``) return float32."""

    import importlib

    from numba_cuda_mlir.numba_cuda import types
    from numba_cuda_mlir.numba_cuda.typing import templates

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
