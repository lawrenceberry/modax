"""Continuous forward sensitivity analysis for the numba-cuda ensemble solvers.

The solve reaches JAX through an XLA FFI custom call, which autodiff cannot
see into (see "Why continuous forward sensitivities" in
docs/usage/gradients.md). A ``jax.custom_jvp`` rule supplies the derivatives
instead, integrating the sensitivity system alongside the state.

With ``S(t) = dy(t)/dtheta``, differentiating ``y' = f(t, y, p)`` gives the
variational equation

    S' = J_y(t) S + J_p(t),    J_y = df/dy,  J_p = df/dtheta.

Forward mode asks for directional derivatives, ``S dtheta``, and never for
``S`` itself. Contracting the variational equation with the tangent
``(dy0, dp)`` closes on one column,

    s' = J_y s + J_p dp,    s(t0) = dy0,

so the rule integrates the joint system ``[y, s]`` of ``2 n_vars``
components, whatever the number of parameters, and ``jax.jacfwd`` one
column per direction, all in the trajectory's own thread. The kernel reads
each direction as data: a trajectory's parameter row is ``(p, dp_0, ...,
dp_{d-1})``, the callbacks read ``p`` from its front, and the sweep for
column ``b`` seeds the parameters with the window ``dp_b``.

A launch that takes the tangents as data cannot be transposed. Reverse mode
therefore integrates ``S`` itself, a column per moving input, and returns
the tangent as the contraction ``S dtheta``. That contraction is linear in
JAX's own operations, so JAX transposes it into ``S^T ybar``. The cost is
forward mode's, one column per moving input, and no adjoint is solved.

Layout
------
The augmented state is the state followed by one ``n_vars``-long block per
direction, each starting from that direction's ``dy0``::

    z[j]                        = y[j]
    z[n_vars + b * n_vars + r]  = s_b[r]

and the parameter row the state's ``n_params`` parameters followed by one
``n_params``-long direction each::

    row[c]                       = p[c]
    row[n_params + b * n_params + c] = dp_b[c]

``J_y s_b + J_p dp_b`` comes from ``numba_enzyme.jvp`` of the user's
``ode_fn``, seeded over the callback's *flattened* argument list ``(y_0 ...
y_n-1, t, p_0 ... p_m-1)`` with ``(s_b, 0, dp_b)``: the whole right-hand side
in one sweep. Seeding the time argument returns ``df/dt``. No Jacobian is
ever formed, and Enzyme reads only the first ``n_params`` entries of the row
it is handed, so the callbacks never see the directions.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax._src.interpreters.batching import BatchTracer
from jax._src.interpreters.partial_eval import JaxprTracer
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

from modax import _precision
from modax._jax_numba_custom_call import compile_target
from modax._numba_common import OdeFn, SolverStats, as_cuda_device
from modax._params import combine_params
from modax._target import TARGET, Signature, cuda, device_return_type, types

if TARGET == "cuda":
    from numba_enzyme import jvp

Tangent = Callable[..., None]
"""An Enzyme forward sweep: ``(out, *args, *directions)``, writing ``out``."""


SensErrorControl = bool | Literal["scaled"]
"""How a joint solve's steps answer to the sensitivities: not, with ``atol`` as given, or relative to their size."""


def check_error_control(value: SensErrorControl) -> None:
    """Raise ``ValueError`` unless ``value`` is ``True``, ``False`` or ``"scaled"``."""
    if value is not True and value is not False and value != "scaled":
        raise ValueError(
            f'sens_error_control must be True, False or "scaled", got {value!r}'
        )


@dataclass(frozen=True)
class SensitivitySpec:
    """The directions a joint solve carries.

    Hashable and part of the kernel cache keys. ``error_control`` lives here,
    not on the solve, because the error-norm denominator it picks is a
    compile-time constant of the kernel. The launch's ``y0`` holds the state
    and then each direction's ``dy0``, and its parameter row the parameters
    and then each direction's ``dp`` (:attr:`row_width` entries).

    ``pairs`` adds second-order columns. Pair ``(a, b)`` is the column
    ``h = D2 y [d_a, d_b]``, the derivative of direction ``a``'s column along
    direction ``b``. It follows the directions' columns, in the state and in
    the parameter row, where its window holds the second-order seed: the
    variation of ``dp_a`` along ``d_b``, as its ``dy0`` holds that of
    ``dy0_a``.

    Raises:
        ValueError: The spec carries no direction, or a pair names a
            direction it does not have.
    """

    n_vars: int
    n_params: int
    n_dirs: int
    error_control: SensErrorControl = True
    pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.n_dirs < 1:
            raise ValueError("a sensitivity spec must carry at least one direction")
        for a, b in self.pairs:
            if not (0 <= a < self.n_dirs and 0 <= b < self.n_dirs):
                raise ValueError(
                    f"the pair ({a}, {b}) names a direction outside the spec's "
                    f"{self.n_dirs}"
                )

    @property
    def n_sens(self) -> int:
        """The columns beside the state: the directions', then the pairs'."""
        return self.n_dirs + len(self.pairs)

    @property
    def row_width(self) -> int:
        """The parameter row's length: the parameters, then a window per column."""
        return self.n_params * (1 + self.n_sens)

    def direction_offset(self, b: int) -> int:
        """Where column ``b``'s window starts in the parameter row."""
        return self.n_params * (1 + b)

    @property
    def n_aug(self) -> int:
        """Size of the joint ``[y, s_0, ..., h_0, ...]`` system the kernel integrates."""
        return self.n_vars * (1 + self.n_sens)

    @property
    def n_error(self) -> int:
        """Component count the weighted-RMS error norm divides by.

        With the sensitivities out of step-size control their weights are zero, so
        dividing by ``n_vars`` rather than ``n_aug`` reproduces the plain solve's
        error norm, and its step sequence, bit for bit. ``"scaled"`` divides
        the state's error and each column's by ``n_vars`` and takes the largest.
        """
        return self.n_aug if self.error_control is True else self.n_vars


def own_params(n_params: int, spec: SensitivitySpec | None) -> int:
    """The parameters the callbacks read, out of a launch's ``n_params``-wide row.

    Raises:
        ValueError: The row is not as wide as the spec's.
    """
    if spec is None:
        return n_params
    if n_params != spec.row_width:
        raise ValueError(
            f"a joint launch's parameter row has {spec.row_width} entries "
            f"({spec.n_params} parameters and {spec.n_sens} columns), "
            f"got {n_params}"
        )
    return spec.n_params


@functools.cache
def _quantity_signature(n_outputs: int, n_vars: int, n_params: int) -> Signature:
    """The specialisation the tangents differentiate a function ``(y, t, p)`` in."""
    return types.UniTuple(_precision.REAL_T, n_outputs)(
        types.UniTuple(_precision.REAL_T, n_vars),
        _precision.REAL_T,
        types.UniTuple(_precision.REAL_T, n_params),
    )


@functools.cache
def quantity_count(
    quantities: Callable[..., Any], n_vars: int, n_params: int, n_inputs: int = 0
) -> int:
    """How many values ``quantities(y, t, p)`` returns, from its inferred type.

    numba types the function for the tuple arguments the kernel's own state
    and parameter row stand for (and, with ``n_inputs``, a fourth tuple of
    that many inputs), which is all it takes to read the length of the tuple
    it returns. Nothing is launched and no derivative is built.

    Raises:
        TypeError: If the function does not return a tuple of numbers.
    """
    args = (
        types.UniTuple(_precision.REAL_T, n_vars),
        _precision.REAL_T,
        types.UniTuple(_precision.REAL_T, n_params),
        *((types.UniTuple(_precision.REAL_T, n_inputs),) if n_inputs else ()),
    )
    returned = device_return_type(as_cuda_device(quantities), args)
    if not (
        isinstance(returned, types.BaseTuple)
        and len(returned) > 0
        and all(isinstance(t, types.Number) for t in returned)
    ):
        raise TypeError(
            "a save_hook returns a non-empty tuple of numbers, one per quantity "
            f"(write a single one as (q,)); this one returns {returned}"
        )
    return len(returned)


_GROUPS = ("", "u_", "v_", "w_", "a_", "b_", "c_", "d_")
"""The ``(y, t, p)`` groups of a sweep, in the order a kernel passes them: the point, then its directions."""


def _sweep_names(order: int) -> tuple[str, ...]:
    """The arguments of the sweep of one order: ``out``, then ``y``, ``t`` and ``p`` of each group."""
    groups = ("", "d") if order == 1 else _GROUPS[: 2**order]
    return ("out", *(f"{group}{part}" for group in groups for part in "ytp"))


def _refusing(order: int, reason: str) -> Tangent:
    """A sweep that cannot be built: compiling a call of it raises ``ImportError(reason)``.

    A kernel that needs no derivative never types the call, since ``run``
    prunes it on a constant flag, so an explicit solve compiles all the same.
    """
    from numba.extending import intrinsic

    arguments = ", ".join(_sweep_names(order))

    def typing(given: tuple[Any, ...]) -> Any:
        raise ImportError(reason)

    scope: dict[str, Any] = {"typing": typing}
    exec(  # noqa: S102
        f"def sweep(typingctx, {arguments}):\n    return typing(({arguments},))\n",
        scope,
    )
    scope["sweep"] = intrinsic(scope["sweep"])
    exec(f"def refused({arguments}):\n    sweep({arguments})\n", scope)  # noqa: S102
    return cuda.jit(device=True)(scope["refused"])


def _in_double(fn: OdeFn, n_outputs: int) -> Callable[..., Any]:
    """``fn(y, t, p)`` returning float64 from a single-precision build: one value bare, else a tuple.

    numba types the function's own reals as float32 there, and the sweep is
    taken in double (:func:`_host_lowered_sweep`).
    """
    import numba

    inner = numba.njit(error_model="numpy")(getattr(fn, "py_func", fn))
    values = ", ".join(f"f8(r[{j}])" for j in range(n_outputs))
    source = (
        "def in_double(y, t, p):\n"
        "    r = inner(y, t, p)\n"
        f"    return {values if n_outputs == 1 else '(' + values + ')'}\n"
    )
    scope: dict[str, Any] = {"inner": inner, "f8": types.float64}
    exec(source, scope)  # noqa: S102
    return scope["in_double"]


def _widening(
    sweep: Tangent, order: int, n_outputs: int, n_vars: int, n_params: int
) -> Tangent:
    """``sweep`` for float32 callers: its arguments widened to float64, its ``out`` rounded.

    The copies are local arrays of the function's own sizes, ``n_vars`` and
    ``n_params``: a caller's ``y`` or ``p`` may be longer than what the
    function reads, and only that much is copied. Not inlined, so the copies
    are the callee's and go when it returns.
    """
    names = _sweep_names(order)

    def size(name: str) -> int:
        if name == "out":
            return n_outputs
        return n_vars if name.endswith("y") else n_params

    lines = [f"def widened({', '.join(names)}):"]
    passed = []
    for name in names:
        if name.endswith("t") and name != "out":
            passed.append(f"f8({name})")
            continue
        lines.append(f"    {name}_8 = cuda.local.array({size(name)}, f8)")
        if name != "out":
            lines += [
                f"    for j in range(min({size(name)}, {name}.shape[0])):",
                f"        {name}_8[j] = {name}[j]",
            ]
        passed.append(f"{name}_8")
    lines += [
        f"    sweep({', '.join(passed)})",
        f"    for j in range({n_outputs}):",
        "        out[j] = out_8[j]",
    ]
    scope: dict[str, Any] = {"sweep": sweep, "cuda": cuda, "f8": types.float64}
    exec("\n".join(lines) + "\n", scope)  # noqa: S102
    return cuda.jit(device=True)(scope["widened"])


def _host_lowered_sweep(
    fn: OdeFn, order: int, n_outputs: int, n_vars: int, n_params: int
) -> Tangent:
    """The sweep of ``fn`` of one order on the CPU and HIP targets: ``numba_enzyme.jvp``, composed.

    Both targets lower with llvmlite, and numba-enzyme differentiates that IR
    for float64 scalars and 1-D float64 arrays: ``jvp(fn, signature=...)`` is
    called ``(out, y, t, p, dy, dt, dp)`` from compiled code, and
    ``jvp(jvp(...))`` takes the next order's groups after those. Nothing is
    built until a kernel that calls the sweep compiles.

    In single precision the sweeps still differentiate in double: the
    kernel's float32 arguments are widened into local arrays, the derivative
    is taken of the function called with float64 arguments, and the result
    is rounded (:func:`_widening`). A derivative's intermediates span more
    decades than its function's, and which of them leave float32's range
    depends on the order of the operations, which is the compiler's: one
    stiff system's time derivative, about 1e-17 at its start, is NaN when
    numba's IR is differentiated in float32.

    Where numba-enzyme does not import, the sweep raises when a kernel that
    calls it compiles (:func:`_refusing`).
    """
    try:
        from numba_enzyme import inkernel, jvp  # noqa: F401
    except ImportError as exc:
        return _refusing(
            order,
            "a stiff method or a derivative of a solve needs numba-enzyme-cuda "
            f"with its sweeps for compiled callers (0.5.0 or later): {exc}",
        )
    single = _precision.is_single()
    array = types.Array(types.float64, 1, "C")
    result: Any = types.UniTuple(types.float64, n_outputs)
    options: dict[str, Any] = {}
    primal: Any = fn
    if TARGET == "hip":
        from modax._target import forced_hip_arch

        primal, options["cc"] = as_cuda_device(fn), forced_hip_arch()
    elif single:
        primal = _in_double(fn, n_outputs)
        if n_outputs == 1:
            result = types.float64
    sweep = jvp(primal, signature=result(array, types.float64, array), **options)
    for _ in range(order - 1):
        sweep = jvp(sweep)
    if single:
        return _widening(sweep, order, n_outputs, n_vars, n_params)
    return sweep


@functools.cache
def make_tangent(fn: OdeFn, n_outputs: int, n_vars: int, n_params: int) -> Tangent:
    """``D f(y, t, p)[u]`` in one forward sweep, for any direction.

    ``fn`` returns ``n_outputs`` values of ``n_vars`` states: the right-hand
    side, a save hook or a block's outputs. The sensitivity right-hand side
    ``J_y s_b + J_p dp_b`` is the sweep seeded with ``(s_b, 0, dp_b)``.
    Building it from unit columns would cost ``n_vars + 1`` sweeps.
    """
    if TARGET != "cuda":
        return _host_lowered_sweep(fn, 1, n_outputs, n_vars, n_params)
    # For the kernel's own target (compile_target), so the two link on Blackwell.
    return jvp(
        as_cuda_device(fn),
        signature=_quantity_signature(n_outputs, n_vars, n_params),
        cc=compile_target(),
    )


@functools.cache
def make_second_tangent(
    fn: OdeFn, n_outputs: int, n_vars: int, n_params: int
) -> Tangent:
    """``D2 f(y, t, p)[u, v] + D f(y, t, p)[w]``, forward over forward.

    The joint system's off-diagonal Jacobian block holds second derivatives of
    the right-hand side. Seeding ``u = (s_b, 0, dp_b)`` and ``v = (w, 0, 0)``
    applies that block to ``w`` without forming it, and ``v = (0, 1, 0)``
    gives the sensitivity block's ``dF/dt``. numba-enzyme composes ``jvp``
    with itself, so this is the forward sweep of the forward sweep. The extra
    direction ``w`` is the inner direction's own variation. A caller passing
    zero for it gets the plain bilinear form.
    """
    if TARGET != "cuda":
        return _host_lowered_sweep(fn, 2, n_outputs, n_vars, n_params)
    signature = _quantity_signature(n_outputs, n_vars, n_params)
    cc = compile_target()
    return jvp(
        jvp(as_cuda_device(fn), signature=signature, cc=cc), signature=signature, cc=cc
    )


@functools.cache
def make_third_tangent(
    fn: OdeFn, n_outputs: int, n_vars: int, n_params: int
) -> Tangent:
    """The derivative of :func:`make_second_tangent`'s sweep, forward over forward over forward.

    Called as ``(out, x, u, v, w, a, b, c, d)``, each a ``(y, t, p)``, it
    returns

        D3 f[u, v, a] + D2 f[b, v] + D2 f[u, c] + D2 f[w, a] + D f[d].

    A second-order column ``h`` has the rate ``D2 f[u, v] + D f[w]`` with
    ``u`` and ``v`` its two directions' columns and seeds and ``w = (h, 0,
    ddp)``. With ``a``, ``b`` and ``c`` the stage increments of the state
    and of the two columns this is the joint Jacobian's row of ``h`` applied
    to them, and with ``a = (0, 1, 0)`` that row's ``dF/dt``.
    """
    if TARGET != "cuda":
        return _host_lowered_sweep(fn, 3, n_outputs, n_vars, n_params)
    signature = _quantity_signature(n_outputs, n_vars, n_params)
    cc = compile_target()
    return jvp(
        jvp(
            jvp(as_cuda_device(fn), signature=signature, cc=cc),
            signature=signature,
            cc=cc,
        ),
        signature=signature,
        cc=cc,
    )


def clear_caches() -> None:
    """Drop the cached Enzyme derivatives and hook widths.

    The module-level caches otherwise hold every callback's derivatives for
    the life of the process.
    """
    make_tangent.cache_clear()
    make_second_tangent.cache_clear()
    make_third_tangent.cache_clear()
    quantity_count.cache_clear()
    if TARGET != "cuda":
        try:
            from numba_enzyme import hip, njit
        except ImportError:
            return
        (hip if TARGET == "hip" else njit).clear_caches()


def augmented_error_weights(
    weights_arr: npt.NDArray[np.floating], spec: SensitivitySpec
) -> npt.NDArray[np.floating]:
    """``(n, n_vars)`` error weights -> ``(n, n_aug)``.

    A zero weight drops a component from the error norm, so
    ``spec.error_control=False`` makes the joint solve take the plain solve's
    steps exactly, and a ``jax.jvp`` returns the plain call's value bit for
    bit. It is not the default: nothing then ties the sensitivities'
    accuracy to ``rtol``, and a stiff solver taking large steps on an easy state
    can get them badly wrong. ``"scaled"`` has the kernel weigh the columns
    itself, so their weights here are zero too.
    """
    tail = np.ones if spec.error_control is True else np.zeros
    return np.concatenate(
        [
            weights_arr,
            tail(
                (weights_arr.shape[0], spec.n_aug - spec.n_vars),
                dtype=_precision.REAL_NP,
            ),
        ],
        axis=1,
    )


def _zero_tangent(x: ArrayLike) -> jax.Array | npt.NDArray[np.void]:
    """A zero tangent of the type JAX expects for ``x``.

    Integer outputs (the step counters) take the empty ``float0`` type, not a
    zero array of their own dtype.
    """
    if jnp.issubdtype(jnp.result_type(x), jnp.inexact):
        return jnp.zeros_like(x)
    return np.zeros(jnp.shape(x), dtype=jax.dtypes.float0)


RawOutput = tuple[jax.Array, "jax.Array | None", "SolverStats | None"]
"""What the solvers under the JVP and vmap rules return.

``(hist, quantities, stats)``. ``hist`` is ``(N, n_save, n_system)``.
``quantities`` is a save hook's output, ``(N, n_save, 1 + n_sens, n_out)``:
each save's values and then their tangent along every direction of the
launch's spec (``n_sens = 0`` without one), or ``None`` without a hook.
``stats`` is the step counters, or ``None`` when not asked for.
"""


def _reverse_mode(tangents: Sequence[Any]) -> bool:
    """Whether these tangents are reverse mode's: no value yet, to be transposed.

    ``jax.grad``, ``jax.vjp``, ``jax.jacrev`` and ``jax.linearize`` trace the
    rule with partial-evaluation tracers, possibly under ``vmap``. Under
    ``jit`` the tangents are staged values, which ``jit(jvp(f))`` and
    ``grad(jit(f))`` both give, so the second goes directional and fails
    when JAX tries to transpose the launch.
    """
    for tangent in tangents:
        while isinstance(tangent, jax.core.Tracer):
            if isinstance(tangent, JaxprTracer):
                return True
            if not isinstance(tangent, BatchTracer):
                break
            tangent = tangent.val
    return False


DirectionalSolver = Callable[..., tuple[RawOutput, tuple[Any, Any]]]
"""``(y0, t_span, params, dy0, dparams)`` to the :data:`RawOutput` and the
tangents of its history and quantities. The tangents hold the directions on
the axis before last, ``(..., n_dirs, n_vars)`` and ``(..., n_dirs,
n_params)``, and so do the results."""


def _transposable_tangent(
    solver: DirectionalSolver,
    y0: jax.Array,
    t_span: ArrayLike,
    params: jax.Array,
    moving: Sequence[Any],
    n_state_columns: int,
    param_columns: npt.NDArray[np.int64],
) -> tuple[RawOutput, Any]:
    """The solve and its tangent as a linear function JAX can transpose.

    Reverse mode's tangents have no values, so no launch can integrate along
    them. This launches along the unit direction of every moving input
    instead, which returns each trajectory's Jacobian ``S`` (``n_out`` by
    ``n_columns``) and the value from the same solve. The tangent is then
    ``einsum(S, dtheta)``, and JAX transposes that into ``S^T ybar`` by
    itself. ``vmap`` over the unit directions takes the path ``jax.jacfwd``
    takes, so one thread integrates a trajectory and all its columns (or
    ``max_directions_per_thread`` of them).

    ``moving`` holds the tangents of the moving inputs in column order:
    ``y0``'s when ``n_state_columns`` is not zero, then each live leaf's,
    whose columns of the parameter row are ``param_columns``. A trajectory's
    output depends on its own inputs only, so the unit directions are shared
    by the ensemble.
    """
    n_columns = n_state_columns + len(param_columns)
    unit_y0 = np.zeros((n_columns, y0.shape[-1]))
    unit_y0[np.arange(n_state_columns), np.arange(n_state_columns)] = 1.0
    unit_params = np.zeros((n_columns, params.shape[-1]))
    unit_params[n_state_columns + np.arange(len(param_columns)), param_columns] = 1.0

    def along(dy0: jax.Array, dparams: jax.Array):
        return solver(y0, t_span, params, dy0[None, :], dparams[None, :])

    # The primal comes out unmapped, as jacfwd's does: every column shares it.
    out, (jac, jac_q) = jax.vmap(along, out_axes=(None, 0))(
        jnp.asarray(unit_y0), jnp.asarray(unit_params)
    )
    n = out[0].shape[0]
    # (N, n_columns): each trajectory's tangent along its moving inputs
    dtheta = jnp.concatenate(
        [jnp.broadcast_to(d, (n, jnp.shape(d)[-1])) for d in moving], axis=-1
    )
    # jac is (n_columns, N, n_save, 1, n_vars), one direction per launch row
    # in the outputs' own precision: the inputs' tangents may be wider (single precision)
    tangent = jnp.einsum("cnsv,nc->nsv", jac[:, :, :, 0], dtheta).astype(out[0].dtype)
    dq_out = (
        None
        if jac_q is None
        else jnp.einsum("cnso,nc->nso", jac_q[:, :, :, 0], dtheta)[:, :, None].astype(
            jac_q.dtype
        )
    )
    d_stats = jax.tree_util.tree_map(_zero_tangent, out[2])
    return out, (tangent, dq_out, d_stats)


def make_sensitivity_solver(
    primal_solver: Callable[..., RawOutput],
    directional: Callable[[int | None], DirectionalSolver],
    n_vars: int,
    leaf_widths: Sequence[int],
) -> Callable[..., RawOutput]:
    """Attach a forward-sensitivity JVP rule to one solver implementation.

    ``primal_solver`` is the plain solve, ``(y0, t_span, params)``, and
    ``directional(n_columns)`` the solver of the joint system along given
    directions, for a derivative that moves ``n_columns`` inputs of each
    trajectory. Both return a :data:`RawOutput` and must already handle
    ``vmap``. The rule sits *outside* ``custom_vmap`` because that JVP path
    traces to a jaxpr and instantiates every symbolic zero, hiding which
    inputs move.

    The returned function takes ``(y0, t_span, *leaves)``, the leaves of a
    ``params`` pytree (:mod:`modax._params`) with ``leaf_widths`` columns
    each. A leaf whose tangent is a ``SymbolicZero`` moves no column.

    The rule fires only under a JAX differentiation transform, so an
    undifferentiated call pays nothing. It hands the tangents to
    ``directional``, which integrates one column along them: ``jax.jvp``
    costs one column, and ``jax.jacfwd`` one column per direction through
    its ``vmap``.

    The launch takes the tangents as data, so JAX cannot transpose it.
    Reverse mode has no tangent values to hand over either, so the rule
    integrates a column per moving input, the Jacobian ``S``, and returns
    the tangent ``S dtheta`` as an ``einsum`` JAX transposes
    (:func:`_transposable_tangent`).

    Raises:
        NotImplementedError: When differentiating with respect to ``t_span``.
    """
    widths = tuple(int(w) for w in leaf_widths)

    @jax.custom_jvp
    def solve_fn(y0: ArrayLike, t_span: ArrayLike, *leaves: jax.Array) -> RawOutput:
        return primal_solver(y0, t_span, combine_params(leaves))

    @functools.partial(solve_fn.defjvp, symbolic_zeros=True)
    def solve_jvp(
        primals: tuple[ArrayLike, ...],
        tangents: tuple[ArrayLike | SymbolicZero, ...],
    ) -> tuple[RawOutput, Any]:
        y0, t_span, *leaves = primals
        dy0, dt_span, *dleaves = tangents
        params = combine_params(tuple(jnp.asarray(leaf) for leaf in leaves))

        if not isinstance(dt_span, SymbolicZero):
            raise NotImplementedError(
                "differentiating a modax solve with respect to t_span is not "
                "supported; wrap the save times in jax.lax.stop_gradient, or "
                "differentiate with respect to y0 and/or params only"
            )

        live = [i for i, d in enumerate(dleaves) if not isinstance(d, SymbolicZero)]
        wrt_y0 = not isinstance(dy0, SymbolicZero)
        if not (wrt_y0 or live):
            out = primal_solver(y0, t_span, params)
            return out, jax.tree_util.tree_map(_zero_tangent, out)
        y0_arr = jnp.asarray(y0, dtype=_precision.jnp_real())
        n_columns = (n_vars if wrt_y0 else 0) + sum(widths[i] for i in live)
        moving = ([dy0] if wrt_y0 else []) + [dleaves[i] for i in live]
        if _reverse_mode(moving):
            # The row's columns that move, after the state's when it does.
            offsets = np.concatenate([[0], np.cumsum(widths)])
            columns = np.concatenate(
                [np.arange(offsets[i], offsets[i + 1]) for i in live]
                or [np.zeros(0, dtype=np.int64)]
            )
            return _transposable_tangent(
                directional(n_columns),
                y0_arr,
                t_span,
                params,
                moving,
                n_vars if wrt_y0 else 0,
                columns,
            )

        dy0_arr = jnp.asarray(dy0) if wrt_y0 else jnp.zeros_like(y0_arr)
        dparams = combine_params(
            tuple(
                jnp.zeros_like(leaf) if isinstance(d, SymbolicZero) else jnp.asarray(d)
                for leaf, d in zip(leaves, dleaves)
            )
        )
        # one direction: the solver takes them stacked on the axis before last
        out, (tangent, dq_out) = directional(n_columns)(
            y0_arr, t_span, params, dy0_arr[..., None, :], dparams[..., None, :]
        )
        tangent = tangent[:, :, 0]
        d_stats = jax.tree_util.tree_map(_zero_tangent, out[2])
        return out, (tangent, dq_out, d_stats)

    return solve_fn
