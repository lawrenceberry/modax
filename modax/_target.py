"""Which device the kernels are compiled for, and the names they are written in.

The kernels are written against numba-CUDA: ``cuda.jit(device=True)``
functions over thread-local ``cuda.local.array`` buffers, one trajectory per
thread. Nothing in them is collective -- no shared memory a step depends on,
no barrier -- so the same source is also a correct CPU program once those
names mean something there. This module decides the target once, at import,
and exports the names every other module uses:

``TARGET``
    ``"cuda"`` when ``numba_cuda_mlir`` and ``numba_enzyme`` are both
    installed, ``"cpu"`` otherwise. ``MODAX_TARGET=cpu`` forces the CPU target
    where both are possible; ``MODAX_TARGET=cuda`` insists on CUDA and fails
    without it. The choice looks at what is installed, not at the machine: an
    installed CUDA stack with no usable GPU is still the CUDA target, and
    needs ``MODAX_TARGET=cpu`` to run here.

    ``"hip"`` is AMD GPUs through ``numba.hip`` (ROCm's hip-python):
    ``MODAX_TARGET=hip``, or chosen where ``numba.hip`` imports and NVIDIA's
    driver library does not load. Its names are numba.hip's own, with the
    CPU's meanings for what numba.hip lacks (:func:`_hip_namespace`), its
    derivatives are :mod:`modax._enzyme_hip`, and nothing has run it on a
    device yet.

``cuda``, ``types``, ``DeviceFunction``, ``Type``, ``Signature``, ``consteval``
    On CUDA, numba-cuda-mlir's own: the CUDA path differs from one that
    imported them directly by this indirection and nothing else. On the CPU
    they are stand-ins with plain-numba meanings:

    ==============================  ======================================
    ``cuda.jit(device=True)``       ``numba.njit(error_model="numpy")``,
                                    after unrolling ``consteval`` loops
    ``cuda.local.array(n, dtype)``  a zeroed array on the stack (Enzyme),
                                    ``np.zeros(n, dtype)`` (differences)
    ``cuda.const.array_like(a)``    ``a`` (numba freezes a closed-over array)
    ``cuda.shared.array(s, dtype)`` as ``cuda.local.array``
    ``cuda.blockIdx.x`` etc.        ``0``
    ``cuda.grid(1)``                ``0``
    ``cuda.ballot_sync(m, p)``      ``1 if p else 0``
    ``cuda.any_sync(m, p)``         ``p``
    ``cuda.activemask()``           ``1``
    ``cuda.atomic.add``, ``.exch``  a plain read and write
    ``cuda.ldcg(a, i)``             ``a[i]``
    ``cuda.threadfence()``,         nothing
    ``cuda.nanosleep(ns)``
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

A kernel's lane function takes the index of its trajectory. On the device a
lane finds that index from its thread's (``cuda.blockIdx``, ``cuda.threadIdx``,
``cuda.grid``); on the CPU the kernel is a parallel loop that passes it
(:func:`kernel_lines`), and the lane function is the same text on both
targets. The blocks of a graph share one launch on the device, where a
reader waits for the nodes its upstream publishes; here they run one after
another, each after those it reads, so every wait returns at once and the
atomics the lanes coordinate through are plain reads and writes.

``consteval`` loops, which numba-cuda-mlir unrolls before it types a
function, are unrolled here by the same pass, a copy of numba-cuda-mlir
0.5.1's ``ast_transforms`` under ``modax/_vendor`` with its imports changed
and nothing else (Apache-2.0, its licence beside it): :func:`_unroll`.

With Enzyme the CPU target's derivatives are those of CUDA: the kernels take
the same Jacobian writer (``_make_literal_seed_jacobian`` in
``modax/_rodas5P.py``, one direction a sweep) and forward sweeps, built by
:mod:`modax._enzyme_cpu` instead of ``numba_enzyme.jvp``. With finite
differences the Jacobian is ``make_difference_jacobian`` in
``modax/_rodas5P.py`` and the sweeps are :mod:`modax._differences`: accurate
to rounding over a step, not to rounding, and unable to see past a switch in
the function the way a derivative does. Both modules say what that costs.

In single precision (``modax.set_precision("single")``) the CPU target makes
the same changes to numba's typing as the device target makes to
numba-cuda-mlir's (:func:`install_single_typing`), with the differences that
function and [`modax._enzyme_cpu`][] record: the sweeps differentiate in
double, operations on integers alone stay double, and division is IEEE's.
Finite differences are refused in single precision.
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
_HIP_ARCH_ENV_VAR = "MODAX_HIP_ARCH"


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


def hip_module(name: str = "") -> Any:
    """``numba.hip``, or its submodule ``name``, imported when asked for.

    Through ``importlib``: numba-hip is an optional package, and the type
    checker runs without it.
    """
    return importlib.import_module("numba.hip" + (f".{name}" if name else ""))


def _hip_unavailable() -> str | None:
    """Why ``numba.hip`` cannot compile here, or ``None`` when it can.

    The package (``numba-hip``, from ROCm's hip-python) imports only against
    a ROCm installation of the release its bindings were built for.
    """
    try:
        found = importlib.util.find_spec("numba.hip") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        return "numba-hip is not installed"
    try:
        hip_module()
    except Exception as exc:  # noqa: BLE001  (a missing ROCm library is an OSError or an ImportError)
        return f"numba.hip does not import ({type(exc).__name__}: {exc})"
    return None


def _nvidia_driver() -> bool:
    """Whether NVIDIA's driver library loads: the machine could run the CUDA target."""
    import ctypes

    for name in ("libcuda.so.1", "nvcuda.dll"):
        try:
            ctypes.CDLL(name)
        except OSError:
            continue
        return True
    return False


def _choose() -> Literal["cuda", "hip", "cpu"]:
    requested = os.environ.get(_ENV_VAR, "auto").strip().lower()
    requested = {"amd": "hip", "rocm": "hip"}.get(requested, requested)
    if requested not in ("auto", "cuda", "hip", "cpu"):
        raise ValueError(
            f"{_ENV_VAR} must be 'auto', 'cuda', 'hip' or 'cpu'; got {requested!r}"
        )
    if requested == "cpu":
        return "cpu"
    if requested == "hip":
        reason = _hip_unavailable()
        if reason is not None:
            raise ImportError(f"{_ENV_VAR}=hip, but {reason}")
        return "hip"
    missing = _missing_cuda_packages()
    if requested == "cuda":
        if missing:
            raise ImportError(
                f"{_ENV_VAR}=cuda, but {' and '.join(missing)} "
                f"{'is' if len(missing) == 1 else 'are'} not installed"
            )
        return "cuda"
    hip = _hip_unavailable() is None
    if not missing and not (hip and not _nvidia_driver()):
        return "cuda"
    return "hip" if hip else "cpu"


TARGET: Literal["cuda", "hip", "cpu"] = _choose()
"""The device the kernels are compiled for."""


def _choose_derivatives(target: str) -> Literal["enzyme", "differences"]:
    requested = os.environ.get(_DERIVATIVES_ENV_VAR, "auto").strip().lower()
    if requested not in ("auto", "enzyme", "differences"):
        raise ValueError(
            f"{_DERIVATIVES_ENV_VAR} must be 'auto', 'enzyme' or 'differences'; "
            f"got {requested!r}"
        )
    if target != "cpu":
        # the device targets have no finite differences: on HIP a sweep that
        # cannot be built says why when a kernel first needs it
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
"""How a user's function is differentiated; ``"enzyme"`` on CUDA and HIP."""

DRIVER_COLUMNS = 3
"""The entries a finite difference reads at the end of the parameter row it is handed.

``atol / rtol``, the first step and ``rtol``: the scale of a state or a time
near zero, and how fine a step is worth taking (:mod:`modax._differences`).
"""

N_DRIVER_COLUMNS = (
    DRIVER_COLUMNS if TARGET == "cpu" and CPU_DERIVATIVES == "differences" else 0
)
"""How many entries a lane appends to its local parameter row: :data:`DRIVER_COLUMNS` with finite differences, none with Enzyme."""


def _unroll(function: Callable[..., Any]) -> Callable[..., Any]:
    """``function`` with its ``consteval`` loops unrolled and values made constants.

    numba-cuda-mlir's own passes (:mod:`modax._vendor.ast_transforms`), run
    when the function is decorated. There they run when it first compiles, so
    a function nothing calls may unroll to an empty body, or leave an empty
    branch: each gets a ``pass``.
    """
    import ast

    from modax._vendor import ast_transforms as passes

    tree = passes.get_function_ast(function)
    if tree is None:
        return function
    context = passes.TransformContext(
        func=function, targetoptions={"experimental_ast_transforms": True}
    )
    tree, modified = passes.create_default_pipeline().run(tree, context)
    if not modified:
        return function
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.If, ast.For, ast.While, ast.With)):
            if not node.body:
                node.body = [ast.Pass()]
    ast.fix_missing_locations(tree)
    return passes.recompile_function(function, tree, context.stored_values)


def _names_consteval(function: Any) -> bool:
    """Whether ``function``'s module or closure holds ``consteval``, which is when numba-cuda-mlir unrolls unasked."""
    marker = globals().get("consteval")
    if any(value is marker for value in function.__globals__.values()):
        return True
    for cell in function.__closure__ or ():
        try:
            if cell.cell_contents is marker:
                return True
        except ValueError:
            pass
    return False


def _cpu_namespace() -> tuple[Any, Any, Any, Any, Any]:
    """The CPU meanings of ``cuda``, ``types``, ``DeviceFunction``, ``Type``, ``Signature``."""
    from numba import njit
    from numba import types as numba_types
    from numba.core.registry import CPUDispatcher
    from numba.core.typing.templates import Signature as NumbaSignature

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
    def ballot_sync(mask, predicate):
        return 1 if predicate else 0

    @device
    def any_sync(mask, predicate):
        return predicate

    @device
    def activemask():
        return 1

    # One lane runs at a time against a given row of a shared array (see
    # :func:`kernel_lines`), so an atomic is the plain operation and a fence
    # or a wait has nothing to order.
    @device
    def atomic_add(array, index, value):
        old = array[index]
        array[index] = old + value
        return old

    @device
    def atomic_exch(array, index, value):
        old = array[index]
        array[index] = value
        return old

    @device
    def ldcg(array, index):
        return array[index]

    @device
    def threadfence():
        return None

    @device
    def nanosleep(nanoseconds):
        return None

    def jit(*args: Any, **options: Any) -> Any:
        """``cuda.jit``: ``njit``, whatever CUDA options (``device``, ``inline``, ``max_registers``) it was given.

        The function's ``consteval`` loops are unrolled first, with
        numba-cuda-mlir's own pass (:func:`_unroll`), when
        ``experimental_ast_transforms`` is true or, left unsaid, when the
        function can see ``consteval``.
        """

        def compiled(function: Any) -> Any:
            if isinstance(function, CPUDispatcher):
                return function
            unroll = options.get("experimental_ast_transforms")
            if unroll is None:
                unroll = _names_consteval(function)
            return device(_unroll(function) if unroll else function)

        if len(args) == 1 and callable(args[0]) and not options:
            return compiled(args[0])
        return compiled

    name = f"{__name__}.cuda"
    namespace: Any = _pytypes.ModuleType(name)
    local: Any = _pytypes.ModuleType(f"{name}.local")
    const: Any = _pytypes.ModuleType(f"{name}.const")
    local.array = local_array  # type: ignore[attr-defined]
    const.array_like = array_like  # type: ignore[attr-defined]
    namespace.local = local  # type: ignore[attr-defined]
    namespace.const = const  # type: ignore[attr-defined]
    # modules, so that numba resolves ``cuda.blockIdx.x`` to the constant
    for index_name in ("blockIdx", "threadIdx", "blockDim", "shared"):
        index: Any = _pytypes.ModuleType(f"{name}.{index_name}")
        index.x = 0  # type: ignore[attr-defined]
        setattr(namespace, index_name, index)
        sys.modules[index.__name__] = index
    namespace.shared.array = local_array  # type: ignore[attr-defined]
    namespace.grid = grid  # type: ignore[attr-defined]
    namespace.ballot_sync = ballot_sync  # type: ignore[attr-defined]
    namespace.any_sync = any_sync  # type: ignore[attr-defined]
    namespace.activemask = activemask  # type: ignore[attr-defined]
    namespace.ldcg = ldcg  # type: ignore[attr-defined]
    namespace.threadfence = threadfence  # type: ignore[attr-defined]
    namespace.nanosleep = nanosleep  # type: ignore[attr-defined]
    atomic: Any = _pytypes.ModuleType(f"{name}.atomic")
    atomic.add = atomic_add  # type: ignore[attr-defined]
    atomic.exch = atomic_exch  # type: ignore[attr-defined]
    namespace.atomic = atomic  # type: ignore[attr-defined]
    sys.modules[atomic.__name__] = atomic
    namespace.jit = jit  # type: ignore[attr-defined]
    # "a solve can run here", which is what callers ask it for
    namespace.is_available = lambda: True  # type: ignore[attr-defined]
    namespace.to_device = np.ascontiguousarray  # type: ignore[attr-defined]
    # numba resolves a module's attributes at compile time only for modules it
    # can find again by name.
    sys.modules[name] = namespace
    sys.modules[local.__name__] = local
    sys.modules[const.__name__] = const
    return namespace, numba_types, CPUDispatcher, numba_types.Type, NumbaSignature


def _hip_namespace() -> tuple[Any, Any, Any, Any, Any]:
    """The HIP meanings of ``cuda``, ``types``, ``DeviceFunction``, ``Type``, ``Signature``.

    ``numba.hip`` mirrors ``numba.cuda``, so most names are its own: ``jit``,
    ``local.array``, ``const.array_like``, ``shared.array``, ``grid``. What
    it lacks takes the CPU target's meaning, for the same reason: a lane
    decides for itself where a warp votes, and the blocks of a graph run in
    one launch after another, so an atomic is a plain read and write and a
    wait returns at once.
    """
    from numba import types as numba_types
    from numba.core.typing.templates import Signature as NumbaSignature

    hip = hip_module()
    HIPDispatcher = hip_module("dispatcher").HIPDispatcher
    device = hip.jit(device=True)

    @device
    def ballot_sync(mask, predicate):
        return 1 if predicate else 0

    @device
    def any_sync(mask, predicate):
        return predicate

    @device
    def activemask():
        return 1

    @device
    def atomic_add(array, index, value):
        old = array[index]
        array[index] = old + value
        return old

    @device
    def atomic_exch(array, index, value):
        old = array[index]
        array[index] = value
        return old

    @device
    def ldcg(array, index):
        return array[index]

    @device
    def threadfence():
        return None

    @device
    def nanosleep(nanoseconds):
        return None

    def jit(*args: Any, **options: Any) -> Any:
        """``cuda.jit``: ``hip.jit``, after unrolling ``consteval`` loops as on the CPU.

        ``device`` passes through. numba-cuda-mlir's ``inline``,
        ``max_registers`` and ``experimental_ast_transforms`` have no
        counterpart: ROCm's compiler decides what to inline and how many
        registers a lane takes.
        """

        def compiled(function: Any) -> Any:
            if isinstance(function, HIPDispatcher):
                return function
            unroll = options.get("experimental_ast_transforms")
            if unroll is None:
                unroll = _names_consteval(function)
            body = _unroll(function) if unroll else function
            return hip.jit(device=bool(options.get("device")))(body)

        if len(args) == 1 and callable(args[0]) and not options:
            return compiled(args[0])
        return compiled

    name = f"{__name__}.cuda"
    namespace: Any = _pytypes.ModuleType(name)
    for own in ("local", "const", "shared", "grid", "gridsize"):
        setattr(namespace, own, getattr(hip, own))

    # numba.hip types its stubs as attributes of its own module. Reached
    # through this one they need saying again.
    from numba.core.typing.templates import AttributeTemplate

    typing_registry = hip_module("typing_lowering.registries").typing_registry

    @typing_registry.register_attr
    class NamespaceTemplate(AttributeTemplate):
        key = numba_types.Module(namespace)

        def resolve_local(self, module):
            return numba_types.Module(hip.local)

        def resolve_const(self, module):
            return numba_types.Module(hip.const)

        def resolve_shared(self, module):
            return numba_types.Module(hip.shared)

    for standin in (ballot_sync, any_sync, activemask, ldcg, threadfence, nanosleep):
        setattr(namespace, standin.py_func.__name__, standin)
    atomic: Any = _pytypes.ModuleType(f"{name}.atomic")
    atomic.add = atomic_add
    atomic.exch = atomic_exch
    namespace.atomic = atomic
    namespace.jit = jit
    namespace.is_available = hip.is_available
    namespace.to_device = hip.to_device
    sys.modules[name] = namespace
    sys.modules[atomic.__name__] = atomic
    return namespace, numba_types, HIPDispatcher, numba_types.Type, NumbaSignature


def hip_arch() -> str:
    """The AMD GPU architecture kernels and derivatives are compiled for, such as ``gfx1100``.

    The current device's. ``MODAX_HIP_ARCH`` names one where there is no
    device, which is enough to compile a kernel and inspect what comes out,
    and never to run it.
    """
    forced = os.environ.get(_HIP_ARCH_ENV_VAR, "").strip()
    if forced:
        return forced
    return str(hip_module().get_current_device().amdgpu_arch)


def _compile_without_device(arch: str) -> None:
    """Point ``numba.hip``'s compiler at ``arch`` where it would ask the driver for a device.

    For ``MODAX_HIP_ARCH``: numba.hip reads the architecture from the current
    device whenever it compiles, and has no option to name one. This replaces
    those lookups, so kernels compile on a machine with ROCm's compiler and
    no AMD GPU. Nothing can launch.
    """
    codegen, compiler, dispatcher = (
        hip_module(name) for name in ("codegen", "compiler", "dispatcher")
    )

    class Device:
        amdgpu_arch = arch

    class Context:
        device = Device()

    for module in (compiler, dispatcher):
        module.get_current_device = lambda: Device()
    codegen.devices.get_context = lambda *args, **kwargs: Context()


if TYPE_CHECKING or TARGET == "cuda":
    from numba_cuda_mlir import cuda, types
    from numba_cuda_mlir.cuda.experimental import consteval
    from numba_cuda_mlir.descriptor import MLIRDispatcher as DeviceFunction
    from numba_cuda_mlir.numba_cuda.types import Type
    from numba_cuda_mlir.numba_cuda.typing.templates import Signature
else:
    if TARGET == "hip":
        if os.environ.get(_HIP_ARCH_ENV_VAR, "").strip():
            _compile_without_device(os.environ[_HIP_ARCH_ENV_VAR].strip())
        cuda, types, DeviceFunction, Type, Signature = _hip_namespace()
    else:
        cuda, types, DeviceFunction, Type, Signature = _cpu_namespace()

    def consteval(value: Any) -> Any:
        """The marker ``cuda.jit(experimental_ast_transforms=True)`` unrolls; never called."""
        raise RuntimeError("consteval outside a function compiled with AST transforms")


def available() -> bool:
    """Whether a solve can run here: a CUDA or an AMD device is present, or the target is the CPU."""
    return bool(cuda.is_available())  # ty: ignore[unresolved-attribute]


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


def device_return_type(function: Any, argument_types: tuple[Any, ...]) -> Any:
    """The type a device function returns for arguments of ``argument_types``."""
    if TARGET != "cpu":
        return function.compile_device(argument_types).signature.return_type
    function.compile(tuple(argument_types))
    return function.overloads[tuple(argument_types)].signature.return_type


def kernel_lines(parameters: str, loops: list[tuple[str, str]]) -> list[str]:
    """The source of a kernel's CPU form, ``kernel(parameters)``: a parallel loop over each ensemble.

    ``loops`` holds, for each ensemble in turn, the expression of its size
    and the call that integrates its trajectory ``i``. On the device a lane
    finds ``i`` from its thread's index; here the loop passes it. The
    ensembles of a graph run one after another, each after those it reads,
    so a reader finds every node it waits for already published.

    Trajectories take very different numbers of steps, and numba's default
    threading layer hands each thread a fixed share of a loop, so a loop over
    the trajectories leaves most threads idle while one finishes the expensive
    share. The loop is therefore over the threads, each of which claims the
    next unclaimed trajectory from a shared counter until none is left.
    :func:`run_ensemble` runs it with ``numba.parallel_chunksize(1)``, so that
    each thread gets one iteration.

    An exception raised inside the parallel loop is lost, and with it whatever
    the thread had left to do. Device code raises none of its own, but numba's
    bounds checking does (``NUMBA_BOUNDSCHECK=1``), so an out-of-bounds index
    in a kernel shows up only when the loop is serial: ``MODAX_SERIAL=1`` makes
    it one, for debugging.

    Compile the function with :func:`jit_kernel`, with :func:`kernel_names`
    among its globals.
    """
    lines = [f"def kernel({parameters}):"]
    for k, (size, call) in enumerate(loops):
        lines.append(f"    n_{k} = {size}")
        if os.environ.get(_SERIAL_ENV_VAR):
            lines += [f"    for i in range(n_{k}):", f"        {call}"]
            continue
        lines += [
            f"    counter_{k} = np.zeros(1, np.int64)",
            f"    for thread in prange(min(n_{k}, get_num_threads())):",
            "        while True:",
            f"            i = claim_next(counter_{k})",
            f"            if i >= n_{k}:",
            "                break",
            f"            {call}",
        ]
    return lines


def kernel_names() -> dict[str, Any]:
    """The names :func:`kernel_lines` uses."""
    from numba import get_num_threads, prange

    return {
        "np": np,
        "prange": prange,
        "get_num_threads": get_num_threads,
        "claim_next": _claim_next(),
    }


def jit_kernel(kernel: Callable[..., None]) -> Any:
    """Compile a kernel written by :func:`kernel_lines`."""
    from numba import njit

    parallel = not os.environ.get(_SERIAL_ENV_VAR)
    return njit(parallel=parallel, error_model="numpy")(kernel)


def install_single_typing() -> None:
    """Make numba type everything real as float32: the CPU form of ``modax._precision._install_single_typing``.

    The same changes, but for one noted below, made to numba itself where the CUDA target makes
    them to the copy of numba inside numba-cuda-mlir: a Python float and a
    NumPy float64 scalar are float32, an integer meeting a float32 converts
    to float32, ``float(i)`` is float32, and a float32 unifies with an integer
    to float32. They hold for every
    function numba compiles in the process afterwards, modax's or not. The
    link options of the device (approximate division, denormals flushed)
    have no counterpart here: a division is IEEE's.
    """
    import importlib

    from numba.core import types as nb
    from numba.core.typeconv.rules import default_type_manager
    from numba.core.typing import templates
    from numba.core.typing.context import BaseContext
    from numba.core.typing.typeof import typeof_impl

    @typeof_impl.register(float)
    def _typeof_float(val, c):
        return nb.float32

    @typeof_impl.register(np.float64)
    def _typeof_np_float64(val, c):
        return nb.float32

    for integer in (
        nb.int8, nb.int16, nb.int32, nb.int64,
        nb.uint8, nb.uint16, nb.uint32, nb.uint64, nb.boolean,
    ):  # fmt: skip
        default_type_manager.set_safe_convert(integer, nb.float32)
        # Not also made an unsafe conversion to float64, as on the device: a
        # sweep differentiates in float64 (modax._enzyme_cpu), so an integer
        # does meet one here, and must still become one. Against a float32
        # the float32 signature wins without it, needing no promotion.

    # The device's patch also makes the integer-only operations that return
    # float64 (``i / n``, ``math.sqrt(i)``, ``math.atan2(i, j)``) return
    # float32. numba's lowering of them returns a double whatever their
    # templates say, so here they stay float64, and widen what they meet until
    # it is stored: a difference from the device in the last bits of such an
    # expression, where a kernel has one. ``float(i)`` does convert.
    builtins: Any = importlib.import_module("numba.core.typing.builtins")
    float_generic = builtins.Float.generic

    def generic(self, args, kws):
        sig = float_generic(self, args, kws)
        if (
            sig is not None
            and sig.return_type == nb.float64
            and sig.args[0] != nb.float64
        ):
            sig = templates.signature(nb.float32, *sig.args)
        return sig

    builtins.Float.generic = generic
    unify = BaseContext.unify_pairs

    def unify_pairs(self, first, second):
        out = unify(self, first, second)
        if out == nb.float64 and nb.float64 not in (first, second):
            out = nb.float32
        return out

    BaseContext.unify_pairs = unify_pairs


# One launch at a time: numba's workqueue threading layer aborts the process
# when two parallel regions start at once, and JAX may call back from two of
# its own threads.
_LAUNCH_LOCK = threading.Lock()


def run_ensemble(driver: Callable[..., None], *args: Any) -> None:
    """Call a CPU kernel, one iteration of each of its loops to a thread."""
    import numba

    with _LAUNCH_LOCK, numba.parallel_chunksize(1):
        driver(*args)
