"""What the kernels share: callback coercion, solve settings, the step
controller and the kernel signature."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Sequence, TypeAlias, TypedDict

import jax
import numpy as np
import numpy.typing as npt
from jax.typing import ArrayLike

from modax import _precision
from modax._compile_once import install as _compile_callees_once
from modax._compile_once import install_inliner as _install_inliner
from modax._jax_numba_custom_call import (
    ABI_ARRAY,
    ABI_SCALAR_F32,
    ABI_SCALAR_F64,
    ABI_SCALAR_I32,
)
from modax._target import TARGET, Type, cuda, types
from modax._target import DeviceFunction as MLIRDispatcher

if TARGET == "cuda":
    # numba-cuda-mlir compiles every device callee twice without it (modax._compile_once)
    _compile_callees_once()
    # and its inliner rebuilds and copies a callee at every call site
    _install_inliner()

OdeFn: TypeAlias = (
    Callable[[Sequence[float], float, Sequence[float]], tuple[float, ...]]
    | MLIRDispatcher
)
"""The right-hand side, ``(y, t, p) -> tuple`` of scalars.

:py:obj:`as_cuda_device <modax._numba_common.as_cuda_device>` compiles a plain
function with ``cuda.jit(device=True)`` and passes a compiled one through.
"""


class SolverStats(TypedDict):
    """The ``return_stats`` dict: per-trajectory ``(N,)`` step counters."""

    accepted_steps: jax.Array
    rejected_steps: jax.Array
    loop_steps: jax.Array


SolveOutput: TypeAlias = jax.Array | tuple[jax.Array, SolverStats]
"""What an unhooked solve returns: the history, with the stats when asked."""

HookedOutput: TypeAlias = (
    tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, SolverStats]
)
"""What a hooked solve returns: the history and the hook's ``(N, n_save,
n_out)`` quantities, with the stats when asked."""

SaveHook: TypeAlias = (
    Callable[[Sequence[float], float, Sequence[float]], tuple[float, ...]]
    | MLIRDispatcher
)
"""A save hook, ``(y, t, p) -> tuple`` of the quantities to keep at every save.

Shaped like the right-hand side, and compiled the same way. The length of the
tuple it returns is the number of quantities, read from its inferred type.
"""


@dataclass(frozen=True)
class SolveSettings:
    """Per-call settings a solve passes to the kernel at launch.

    These select no compiled code. The tolerances, ``first_step`` and
    ``max_steps`` go in as scalars and the error weights as an array input.
    """

    rtol: float
    atol: float
    first_step: float | None
    max_steps: int
    error_weights: ArrayLike | None

    @property
    def dt0(self) -> float:
        """The kernel's initial step, from ``first_step``.

        The host can't derive it from the save times, which are tracers under
        ``jit`` and the ``custom_vmap`` rule. Without ``first_step`` it is 0,
        a sentinel that makes each kernel start from 1e-6 of its own
        integration window.
        """
        return float(0.0 if self.first_step is None else self.first_step)


@dataclass(frozen=True)
class PIDGains:
    """Gains of the proportional-integral-derivative step controller.

    The default ``(0, 1, 0)`` is the elementary integral controller. Non-zero
    proportional and derivative gains smooth the step-size sequence and cut
    rejected steps on stiff and mildly oscillatory problems. That narrows the
    spread of step counts across an ensemble, and so the divergence between
    threads of a warp.

    Attributes:
        pcoeff: Proportional gain ``k_P``. Defaults to 0.
        icoeff: Integral gain ``k_I``. Defaults to 1.
        dcoeff: Derivative gain ``k_D``. Defaults to 0.
    """

    pcoeff: float = 0.0
    icoeff: float = 1.0
    dcoeff: float = 0.0

    def exponents(self, order: int) -> tuple[float, float, float]:
        """``(e1, e2, e3)`` of Soderlind's controller for an error of ``order``.

        ``h_next = h * 0.9 * err^e1 * err_prev^e2 * err_prev2^e3``, with
        ``e1 = -(k_I + k_P + k_D) / q``, ``e2 = (k_P + 2 k_D) / q`` and
        ``e3 = -k_D / q``. The defaults give ``e1 = -1 / q`` and
        ``e2 = e3 = 0``, which is exactly the elementary controller.
        """
        q = -1.0 / order
        return (
            q * (self.icoeff + self.pcoeff + self.dcoeff),
            -q * (self.pcoeff + 2.0 * self.dcoeff),
            q * self.dcoeff,
        )


SAFETY = 0.9


# Every kernel takes the same arguments -- the ensemble inputs, the scalar
# step-control settings, the history and counter outputs, and the save hook's
# output rows -- so their types and ABI kinds are declared once here.
def solver_argtypes(table: bool = False, publish: bool = False) -> tuple[Type, ...]:
    """The kernel argument types, in the precision in force (:mod:`modax._precision`).

    With ``table`` the kernel reads inputs: the table and each trajectory's
    row of it come after the error weights. With ``publish`` it writes
    outputs for another system: their nodes and each trajectory's count of
    them come last.
    """
    real = _precision.REAL_T
    real_1d, real_2d, int_1d = real[::1], real[:, ::1], types.int32[::1]
    return (
        real_2d,  # y0
        real_1d,  # times: n_save shared, or N * n_save, one row per trajectory
        real_2d,  # params
        real,  # dt0
        real,  # rtol
        real,  # atol
        types.int32,  # max_steps
        types.int32,  # time_rows: 1 for a shared grid, else N
        real_2d,  # error weights
        *((real[:, :, ::1], types.int32[:, ::1]) if table else ()),  # table, rows
        real[:, :, ::1],  # hist
        int_1d,  # accepted steps
        int_1d,  # rejected steps
        int_1d,  # loop steps
        real_2d,  # the (n, hook_size) rows a save hook writes
        *((real[:, :, ::1], int_1d) if publish else ()),  # the outputs' nodes, count
    )


def solver_input_kinds(table: bool = False) -> tuple[int, ...]:
    """How the launch passes each kernel argument before the outputs: an array or a scalar of its width."""
    scalar = ABI_SCALAR_F32 if _precision.is_single() else ABI_SCALAR_F64
    return (
        ABI_ARRAY,
        ABI_ARRAY,
        ABI_ARRAY,
        scalar,
        scalar,
        scalar,
        ABI_SCALAR_I32,
        ABI_SCALAR_I32,
        ABI_ARRAY,
        *((ABI_ARRAY, ABI_ARRAY) if table else ()),
    )


def build_error_weights(
    error_weights: ArrayLike | None, n: int, n_vars: int
) -> npt.NDArray[np.floating]:
    """Broadcast a user ``error_weights`` argument to an ``(n, n_vars)`` array.

    ``None`` gives all ones. A 1-D array of length ``n_vars`` applies to every
    trajectory, and a 2-D ``(n, n_vars)`` array passes through as it is. The
    kernel reads it per component as the weight in each error contribution.

    A launch that ``jax.vmap`` made of ``B`` ensembles of ``N`` trajectories
    has ``n = B N`` of them, ensemble ``b``'s trajectory ``i`` at row
    ``b N + i``, and the weights of one ensemble: their ``N`` rows repeat in
    that order. The kernel reads a row per trajectory and checks no bound, so
    any other row count is refused here.

    Raises:
        ValueError: The weights are not ``n_vars`` wide, or their rows do not
            divide the launch's trajectories.
    """
    if error_weights is None:
        return np.ones((n, n_vars), dtype=_precision.REAL_NP)
    weights = np.asarray(error_weights, dtype=_precision.REAL_NP)
    if weights.ndim not in (1, 2) or weights.shape[-1] != n_vars:
        raise ValueError(
            f"error_weights must be ({n_vars},) or (N, {n_vars}), got shape {weights.shape}"
        )
    if weights.ndim == 1:
        weights = np.broadcast_to(weights, (n, n_vars))
    elif weights.shape[0] != n:
        rows = weights.shape[0]
        if rows == 0 or n % rows:
            raise ValueError(
                f"error_weights has {rows} rows, the launch {n} trajectories"
            )
        weights = np.tile(weights, (n // rows, 1))
    return np.ascontiguousarray(weights, dtype=_precision.REAL_NP)


@functools.cache
def as_cuda_device(fn: Callable[..., object] | MLIRDispatcher) -> MLIRDispatcher:
    """Return ``fn`` as a CUDA device function, compiling it at most once.

    Applies ``cuda.jit(device=True)`` unless ``fn`` already is one.
    """
    if isinstance(fn, MLIRDispatcher):
        return fn
    return cuda.jit(device=True)(fn)
