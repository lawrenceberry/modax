"""Which device the kernels are compiled for, and the names they are written in.

The kernels are written against numba-CUDA: ``cuda.jit(device=True)``
functions over thread-local ``cuda.local.array`` buffers, one trajectory per
thread. A lane's solve (``run`` in :mod:`modax._generated`) is collective in
two places only: the warp's votes, and the counts a block of a graph raises
for its readers. So the same source is also a correct CPU program once those
names mean something there. This module decides the target once, at import,
and exports the names every other module uses:

``TARGET``
    ``"cuda"`` when ``numba_cuda_mlir`` and ``numba_enzyme`` are both
    installed, ``"cpu"`` otherwise. ``MODAX_TARGET=cpu`` forces the CPU target
    where both are possible; ``MODAX_TARGET=cuda`` insists on CUDA and fails
    without it. The choice looks at what is installed, not at the machine: an
    installed CUDA stack with no usable GPU is still the CUDA target, and
    needs ``MODAX_TARGET=cpu`` to run here.

``cuda``, ``types``, ``consteval``, ``DeviceFunction``
    On CUDA, ``numba_cuda_mlir.cuda``, ``numba_cuda_mlir.types``, its
    ``consteval`` and its ``MLIRDispatcher`` themselves: the CUDA path differs
    from one that imported them directly by this indirection and nothing
    else. On the CPU they are stand-ins with plain-numba meanings:

    ==============================  ======================================
    ``cuda.jit(device=True)``       ``numba.njit(error_model="numpy")`` of
                                    the function with its ``consteval``
                                    rewritten (:mod:`modax._consteval`)
    ``cuda.local.array(n, dtype)``  a zeroed array on the stack (Enzyme),
                                    ``np.zeros(n, dtype)`` (differences)
    ``cuda.const.array_like(a)``    ``a`` (numba freezes a closed-over array)
    ``cuda.shared.array(s, dtype)`` as ``cuda.local.array``
    ``cuda.blockIdx.x`` etc.        ``0``
    ``cuda.grid(1)``                ``0``
    ``cuda.activemask()``           ``1``
    ``cuda.ballot_sync(m, p)``      ``1 if p else 0``
    ``cuda.any_sync(m, p)``         ``p``
    ``types``                       ``numba.types``
    ``DeviceFunction``              numba's CPU dispatcher
    ==============================  ======================================

``CPU_DERIVATIVES``
    How the CPU target differentiates a user's function: ``"enzyme"`` or
    ``"differences"`` (on CUDA always ``"enzyme"``). ``MODAX_CPU_DERIVATIVES``
    chooses: ``auto`` (the default) is Enzyme where it can run
    (:mod:`modax._enzyme_cpu`: numba 0.61, ``numba-enzyme-cuda`` and the LLVM
    15 tools with the Enzyme plugin) and finite differences, with one
    warning saying why, where it cannot; ``enzyme`` insists and fails at
    import without it; ``differences`` never tries. CUDA does not read it.

A lane's solve takes its trajectory's index and votes with the other lanes of
its warp (``cuda.ballot_sync``, ``cuda.any_sync``). On the CPU a warp is one
lane: a ballot is the lane's own predicate, and the lane's source is the
same text on both targets. What differs is the entry point, which on CUDA
finds the index from the thread's and on the CPU is a parallel loop over the
trajectories (:func:`lane_loop`, :func:`jit_driver`). A graph of blocks runs
one block after another there, every block after those it reads, so a reader
finds its upstreams' nodes complete and nothing waits.

With Enzyme the CPU target's derivatives are those of CUDA: the kernels take
the same Jacobian writer (``_make_literal_seed_jacobian`` in
``modax/_rodas5P.py``, one direction a sweep) and forward sweeps, built by
:mod:`modax._enzyme_cpu` instead of ``numba_enzyme.jvp``. With finite
differences the Jacobian is ``make_difference_jacobian`` in
``modax/_rodas5P.py`` and the sweeps are :mod:`modax._differences`: accurate
to rounding over a step, not to rounding, and unable to see past a switch in
the function the way a derivative does. Both modules say what that costs.

The CPU target computes in double precision only
(:func:`modax.set_precision`).
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
import types as _pytypes
import warnings
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np

_ENV_VAR = "MODAX_TARGET"
_SERIAL_ENV_VAR = "MODAX_SERIAL"
_POISON_ENV_VAR = "MODAX_POISON"
_DERIVATIVES_ENV_VAR = "MODAX_CPU_DERIVATIVES"


def _missing_cuda_packages() -> list[str]:
    """The packages of the CUDA stack that are not installed, by import name.

    A CPU stand-in under ``numba_cuda_mlir``'s name counts as missing. Enzyme is
    part of the stack: every implicit solve differentiates through it, and the
    package imports it with the solvers.
    """
    missing = []
    try:
        import numba_cuda_mlir
    except ImportError:
        missing.append("numba_cuda_mlir")
    else:
        if getattr(numba_cuda_mlir, "__cpu_shim__", False):
            missing.append("numba_cuda_mlir")
    try:
        found = importlib.util.find_spec("numba_enzyme") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        missing.append("numba_enzyme")
    return missing


def _choose() -> Literal["cuda", "cpu"]:
    requested = os.environ.get(_ENV_VAR, "auto").strip().lower()
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError(
            f"{_ENV_VAR} must be 'auto', 'cuda' or 'cpu'; got {requested!r}"
        )
    if requested == "cpu":
        return "cpu"
    missing = _missing_cuda_packages()
    if not missing:
        return "cuda"
    if requested == "cuda":
        raise ImportError(
            f"{_ENV_VAR}=cuda, but {' and '.join(missing)} "
            f"{'is' if len(missing) == 1 else 'are'} not installed"
        )
    return "cpu"


TARGET: Literal["cuda", "cpu"] = _choose()
"""The device the kernels are compiled for."""


def _choose_derivatives(target: str) -> Literal["enzyme", "differences"]:
    requested = os.environ.get(_DERIVATIVES_ENV_VAR, "auto").strip().lower()
    if requested not in ("auto", "enzyme", "differences"):
        raise ValueError(
            f"{_DERIVATIVES_ENV_VAR} must be 'auto', 'enzyme' or 'differences'; "
            f"got {requested!r}"
        )
    if target == "cuda":
        return "enzyme"
    if requested == "differences":
        return "differences"
    from modax._enzyme_cpu import unavailable

    reason = unavailable()
    if reason is None:
        return "enzyme"
    if requested == "enzyme":
        raise ImportError(
            f"{_DERIVATIVES_ENV_VAR}=enzyme, but Enzyme cannot run on the CPU here: "
            f"{reason}. See modax/_enzyme_cpu.py and cpu_harness/README.md."
        )
    warnings.warn(
        f"modax: Enzyme cannot run on the CPU target here ({reason}); its "
        "derivatives are finite differences. "
        f"{_DERIVATIVES_ENV_VAR}=differences chooses them without this warning.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "differences"


CPU_DERIVATIVES: Literal["enzyme", "differences"] = _choose_derivatives(TARGET)
"""How a user's function is differentiated; ``"enzyme"`` on CUDA."""

DRIVER_COLUMNS = 3
"""The entries a finite difference reads at the end of the parameter row it is handed.

``atol / rtol``, the first step and ``rtol``: the scale of a state or a time
near zero, and how fine a step is worth taking (:mod:`modax._differences`).
"""

N_DRIVER_COLUMNS = (
    DRIVER_COLUMNS if TARGET == "cpu" and CPU_DERIVATIVES == "differences" else 0
)
"""How many entries a lane appends to its local parameter row: :data:`DRIVER_COLUMNS` with finite differences, none with Enzyme."""


def _cpu_namespace() -> tuple[Any, Any, Any, Any, Any, Any]:
    """The CPU meanings of ``cuda``, ``types``, ``DeviceFunction``, ``Type``, ``Signature``, ``consteval``."""
    from numba import njit
    from numba import types as numba_types
    from numba.core.registry import CPUDispatcher
    from numba.core.typing.templates import Signature as NumbaSignature

    from modax._consteval import consteval, rewrite, uses_consteval

    # CUDA arithmetic is IEEE: a division by zero is an infinity the step
    # controller rejects, not an exception. numba's default error model would
    # raise there instead, and inside a parallel loop the raise silently ends
    # the thread's share of the ensemble.
    device = njit(error_model="numpy")

    poison = bool(os.environ.get(_POISON_ENV_VAR))
    if CPU_DERIVATIVES == "enzyme":
        # On the stack, as on the device, and so outside numba's allocator,
        # which Enzyme cannot differentiate through. Zeroed for the reason
        # below; NaN under MODAX_POISON.
        from modax._enzyme_cpu import make_stack_array

        local_array = make_stack_array(math.nan if poison else 0.0)

    elif poison:
        # For finding a read of a local array before it is written: every one
        # starts as NaN, which then shows in whatever read it.
        @device
        def local_array(shape, dtype):
            array = np.empty(shape, dtype)
            array.reshape(-1)[:] = np.nan
            return array

    else:
        # Zeroed, not empty: a differenced sweep sizes its step by the entries
        # of the rows it is handed, and one that nothing has written yet must
        # be a number that does no harm (found on the v0.4 hierarchy kernel
        # by starting every local array as NaN, MODAX_POISON=1).
        @device
        def local_array(shape, dtype):
            return np.zeros(shape, dtype)

    @device
    def array_like(array):
        return array

    @device
    def grid(ndim):
        return 0

    @device
    def activemask():
        return 1

    @device
    def ballot_sync(mask, predicate):
        return 1 if predicate else 0

    @device
    def any_sync(mask, predicate):
        return predicate

    def jit(*args: Any, **options: Any) -> Any:
        """``cuda.jit``: ``njit`` of the function with its ``consteval`` rewritten.

        The CUDA options (``device``, ``inline``, ``max_registers``,
        ``experimental_ast_transforms``) mean nothing here. The rewrite
        happens now, not at the first call, so a function that unrolls with
        ``consteval`` sees its closure as it is when it is decorated.
        """

        def decorate(function: Any) -> Any:
            if isinstance(function, CPUDispatcher):
                return function
            if uses_consteval(function):
                function = rewrite(function)
            return device(function)

        if len(args) == 1 and callable(args[0]) and not options:
            return decorate(args[0])
        return decorate

    name = f"{__name__}.cuda"
    namespace: Any = _pytypes.ModuleType(name)
    local: Any = _pytypes.ModuleType(f"{name}.local")
    const: Any = _pytypes.ModuleType(f"{name}.const")
    local.array = local_array
    const.array_like = array_like
    namespace.local = local
    namespace.const = const
    # modules, so that numba resolves ``cuda.blockIdx.x`` to the constant
    for index_name in ("blockIdx", "threadIdx", "blockDim", "shared"):
        index: Any = _pytypes.ModuleType(f"{name}.{index_name}")
        index.x = 0
        setattr(namespace, index_name, index)
        sys.modules[index.__name__] = index
    namespace.shared.array = local_array
    namespace.grid = grid
    namespace.activemask = activemask
    namespace.ballot_sync = ballot_sync
    namespace.any_sync = any_sync
    namespace.jit = jit
    # "a solve can run here", which is what callers ask it for
    namespace.is_available = lambda: True
    namespace.to_device = np.ascontiguousarray
    # numba resolves a module's attributes at compile time only for modules it
    # can find again by name.
    sys.modules[name] = namespace
    sys.modules[local.__name__] = local
    sys.modules[const.__name__] = const
    return (
        namespace,
        numba_types,
        CPUDispatcher,
        numba_types.Type,
        NumbaSignature,
        consteval,
    )


if TYPE_CHECKING or TARGET == "cuda":
    from numba_cuda_mlir import cuda, types
    from numba_cuda_mlir.cuda.experimental import consteval
    from numba_cuda_mlir.descriptor import MLIRDispatcher as DeviceFunction
    from numba_cuda_mlir.numba_cuda.types import Type
    from numba_cuda_mlir.numba_cuda.typing.templates import Signature
else:
    cuda, types, DeviceFunction, Type, Signature, consteval = _cpu_namespace()


def available() -> bool:
    """Whether a solve can run here: a CUDA device is present, or the target is the CPU."""
    return bool(cuda.is_available())  # ty: ignore[unresolved-attribute]


def device_return_type(function: Any, argument_types: tuple[Any, ...]) -> Any:
    """The type a device function returns for arguments of ``argument_types``."""
    if TARGET == "cuda":
        return function.compile_device(argument_types).signature.return_type
    function.compile(tuple(argument_types))
    return function.overloads[tuple(argument_types)].signature.return_type


# --- the CPU launch ---------------------------------------------------------------------


def _claim_next() -> Any:
    """``claim(counter)``: add one to ``counter[0]`` atomically and return what it held."""
    from llvmlite import ir
    from numba import types as numba_types
    from numba.extending import intrinsic

    @intrinsic
    def claim(typingctx, counter):
        def codegen(context, builder, signature, args):
            array = context.make_array(signature.args[0])(context, builder, args[0])
            one = ir.Constant(ir.IntType(64), 1)
            return builder.atomic_rmw("add", array.data, one, "seq_cst")

        return numba_types.int64(counter), codegen

    return claim


def serial() -> bool:
    """Whether the CPU launch runs its trajectories in one thread (``MODAX_SERIAL``)."""
    return bool(os.environ.get(_SERIAL_ENV_VAR))


def lane_loop(count: str, call: str, tag: str = "") -> list[str]:
    """Source lines of one block's CPU launch: ``call`` for every lane ``i`` below ``count``.

    Trajectories take very different numbers of steps, and numba's default
    threading layer hands each thread a fixed share of a loop, so a loop over
    the trajectories leaves most threads idle while one finishes the expensive
    share. The loop is therefore over the threads, each of which claims the
    next unclaimed trajectory from a shared counter until none is left.
    :func:`run_ensemble` runs it with ``numba.parallel_chunksize(1)``, so that
    each thread gets one iteration. ``tag`` tells the loops of one function
    apart.

    An exception raised inside the parallel loop is lost, and with it whatever
    the thread had left to do. Device code raises none of its own, but numba's
    bounds checking does (``NUMBA_BOUNDSCHECK=1``), so an out-of-bounds index
    in a kernel shows up only when the loop is serial: ``MODAX_SERIAL=1`` makes
    it one, for debugging. Without bounds checking such an index reads or
    writes whatever is there, as it does on the device.
    """
    if serial():
        return [f"    for i in range({count}):", f"        {call}"]
    return [
        f"    n{tag} = {count}",
        f"    counter{tag} = np.zeros(1, np.int64)",
        f"    for thread{tag} in prange(min(n{tag}, get_num_threads())):",
        "        while True:",
        f"            i = claim(counter{tag})",
        f"            if i >= n{tag}:",
        "                break",
        f"            {call}",
    ]


def driver_names() -> dict[str, Any]:
    """The names :func:`lane_loop`'s lines use."""
    from numba import get_num_threads, prange

    return {
        "np": np,
        "prange": prange,
        "get_num_threads": get_num_threads,
        "claim": _claim_next(),
    }


def jit_driver(driver: Callable[..., None]) -> Callable[..., None]:
    """Compile a CPU entry point made of :func:`lane_loop` lines."""
    from numba import njit

    return njit(parallel=not serial(), error_model="numpy")(driver)


# One launch at a time: numba's workqueue threading layer aborts the process
# when two parallel regions start at once, and JAX may call back from two of
# its own threads.
_LAUNCH_LOCK = threading.Lock()


def run_ensemble(driver: Callable[..., None], *args: Any) -> None:
    """Call a CPU entry point, one iteration of its loops to a thread."""
    import numba

    with _LAUNCH_LOCK, numba.parallel_chunksize(1):
        driver(*args)
