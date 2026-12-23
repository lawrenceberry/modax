"""The JAX-facing glue: ensemble inputs, the FFI launch and the ``vmap`` rule."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

from modax import _precision
from modax._jax_numba_custom_call import (
    CpuLaunch,
    CudaLaunch,
    HipLaunch,
    ffi_abi_call,
)
from modax._numba_common import (
    SolveSettings,
    build_error_weights,
    solver_input_kinds,
)
from modax._params import Params, as_param_row
from modax._sensitivity import (
    DirectionalSolver,
    RawOutput,
    SensitivitySpec,
    _reverse_mode,
    _zero_tangent,
    augmented_error_weights,
)


def normalize_y0_params(
    y0: ArrayLike, params: ArrayLike
) -> tuple[jax.Array, jax.Array, int, int]:
    """Broadcast ``y0`` and ``params`` to a shared ``(N, ...)`` ensemble layout.

    Each takes 1-D (``(n_vars,)``, ``(n_params,)``) or 2-D (``(N, n_vars)``,
    ``(N, n_params)``) form. A 1-D input repeats across the other's ``N``.

    Returns:
        ``(y0, params, N, n_vars)``, both arrays 2-D in the working
        precision (:func:`modax.set_precision`).

    Raises:
        ValueError: If either input is not 1-D or 2-D, or both are 2-D with
            different leading axes.
    """
    y0_arr = jnp.asarray(y0, dtype=_precision.jnp_real())
    params_arr = jnp.asarray(params, dtype=_precision.jnp_real())

    if y0_arr.ndim not in (1, 2) or params_arr.ndim not in (1, 2):
        raise ValueError(
            "y0 must have shape (n_vars,) or (N, n_vars) and params shape "
            f"(n_params,) or (N, n_params); got y0.shape={y0_arr.shape} and "
            f"params.shape={params_arr.shape}"
        )
    if y0_arr.ndim == 2:
        n = y0_arr.shape[0]
        if params_arr.ndim == 2 and params_arr.shape[0] != n:
            raise ValueError(
                "params must have shape (n_params,) or (N, n_params) when y0 has "
                f"shape (N, n_vars); got y0.shape={y0_arr.shape} and "
                f"params.shape={params_arr.shape}"
            )
    elif params_arr.ndim == 2:
        n = params_arr.shape[0]
    else:
        n = 1

    if y0_arr.ndim == 1:
        y0_arr = jnp.broadcast_to(y0_arr, (n, y0_arr.shape[0]))
    if params_arr.ndim == 1:
        params_arr = jnp.broadcast_to(params_arr, (n, params_arr.shape[0]))
    return y0_arr, params_arr, n, y0_arr.shape[1]


def fold_directions(d, batched: bool, axis_size: int) -> jax.Array:
    """Directions under a vmap, ``(axis, ..., n_dirs, k)`` or shared ``(..., n_dirs, k)``, as ``(..., axis * n_dirs, k)``."""
    d = jnp.asarray(d)
    if not batched:
        d = jnp.broadcast_to(d, (axis_size,) + d.shape)
    d = jnp.moveaxis(d, 0, -3)
    return d.reshape(d.shape[:-3] + (d.shape[-3] * d.shape[-2], d.shape[-1]))


def unfold_tangents(tangent, axis_size: int, n_dirs: int):
    """Every leaf's tangents ``(N, n_save, axis * n_dirs, k)`` back as ``(axis, N, n_save, n_dirs, k)``."""
    return jax.tree_util.tree_map(
        lambda x: jnp.moveaxis(
            x.reshape(x.shape[:2] + (axis_size, n_dirs) + x.shape[3:]), 2, 0
        ),
        tangent,
    )


def fold_pairs(d, batched: bool, axis_size: int, outer: bool) -> jax.Array:
    """Second-order seeds under a vmap, ``(axis, ..., n_in, n_out, k)`` or shared, with the mapped axis folded into one of the two.

    The mapped axis multiplies the outer directions, ``(..., n_in, axis *
    n_out, k)``, or the inner ones, ``(..., axis * n_in, n_out, k)``,
    axis-major as :func:`fold_directions` folds the directions themselves.
    """
    d = jnp.asarray(d)
    if not batched:
        d = jnp.broadcast_to(d, (axis_size,) + d.shape)
    n_in, n_out, k = d.shape[-3:]
    if outer:
        d = jnp.moveaxis(d, 0, -3)
        return d.reshape(d.shape[:-4] + (n_in, axis_size * n_out, k))
    d = jnp.moveaxis(d, 0, -4)
    return d.reshape(d.shape[:-4] + (axis_size * n_in, n_out, k))


def unfold_outer(tangent, axis_size: int, n_out: int):
    """Every leaf's second-order tangents ``(N, n_save, n_in, axis * n_out, k)`` back as ``(axis, N, n_save, n_in, n_out, k)``."""
    return jax.tree_util.tree_map(
        lambda x: jnp.moveaxis(
            x.reshape(x.shape[:3] + (axis_size, n_out) + x.shape[4:]), 3, 0
        ),
        tangent,
    )


REVERSE_OVER_DERIVATIVE = (
    "reverse mode over a derivative of a modax solve is not implemented: take "
    "the outer derivative in forward mode, as jax.hessian (jacfwd of jacrev) "
    "and jax.jacfwd(jax.jacfwd(f)) do"
)


def _batched_like(*groups):
    """The ``out_batched`` tree of a vmap rule: every leaf of each ``(tree, flag)`` takes its flag."""

    def flags(pairs):
        return tuple(
            jax.tree_util.tree_map(lambda _, flag=flag: flag, tree)
            for tree, flag in pairs
        )

    return tuple(flags(pairs) for pairs in groups)


def split_second_order(columns, quantities, stats, n_in: int, n_out: int):
    """A second-order launch's output as the launch along the inner directions and its derivative along the outer ones.

    ``columns`` is the history by column, ``(N, n_save, 1 + n_sens, n)``, and
    ``quantities`` the hook's, laid out the same, or ``None``. Returns
    ``((primal, tangent), (d_primal, d_tangent))``: the first pair is what a
    launch along the inner directions returns, the second its derivative,
    with the outer directions on the axis before last: ``(N, n_save, n_out,
    n)`` and ``(N, n_save, n_in, n_out, n)``.
    """
    first, second = 1 + n_in, 1 + n_in + n_out

    def parts(x):
        return (
            x[:, :, 1:first],
            x[:, :, first:second],
            x[:, :, second:].reshape(x.shape[:2] + (n_in, n_out) + x.shape[3:]),
        )

    inner, outer, pairs = parts(columns)
    q_value, q_inner, q_outer, q_pairs = None, None, None, None
    if quantities is not None:
        q_value = quantities[:, :, :1]
        q_inner, q_outer, q_pairs = parts(quantities)
    primal = (columns[:, :, 0], q_value, stats)
    return (primal, (inner, q_inner)), ((outer, q_outer), (pairs, q_pairs))


def _one_outer(out, d_primal, d_tangent):
    """The tangent of a directional launch's output from a second-order launch with one outer direction."""
    primal, _ = out
    hist, quantities = d_primal
    pairs, q_pairs = d_tangent
    return (
        (
            hist[:, :, 0],
            quantities,  # (N, n_save, 1, n_out), the shape of the values
            jax.tree_util.tree_map(_zero_tangent, primal[2]),
        ),
        (pairs[:, :, :, 0], None if q_pairs is None else q_pairs[:, :, :, 0]),
    )


def second_order_width(cap: int, n_in: int) -> int:
    """The inner directions a thread of a second-order launch holds under ``max_directions_per_thread = cap``.

    A thread integrates ``w`` inner columns, one outer column and their
    ``w`` pairs, ``2 w + 1`` columns, so ``w`` is the most that keeps those
    within the cap, and one when the cap is below three.
    """
    return max(1, min((cap - 1) // 2, n_in))


def second_order_pairs(n_in: int, n_out: int) -> tuple[tuple[int, int], ...]:
    """The pairs of a launch along ``n_in`` directions differentiated along ``n_out`` more.

    The outer directions' columns follow the inner ones', and pair ``b *
    n_out + j`` is inner direction ``b`` along outer direction ``j``.
    """
    return tuple((b, n_in + j) for b in range(n_in) for j in range(n_out))


@dataclass(frozen=True)
class EnsembleInputs:
    """The array inputs of one launch, in kernel order, and their extents.

    ``n_system`` is the number of components the kernel integrates: the
    state dimension, or more when a sensitivity spec augments the state, and
    then ``y0`` and ``weights`` already hold the augmented arrays.
    """

    y0: jax.Array
    times: jax.Array
    params: jax.Array
    weights: jax.Array
    n_system: int
    time_rows: int = 1  # 1 for a shared save grid, N for one per trajectory
    table: jax.Array | None = None  # the inputs' nodes, (R, capacity, width)
    rows: jax.Array | None = None  # each trajectory's rows of the table, (N, U)

    @property
    def n(self) -> int:
        return self.y0.shape[0]

    @property
    def n_params(self) -> int:
        return self.params.shape[1]

    @property
    def n_save(self) -> int:
        return self.times.shape[0] // self.time_rows

    @property
    def arrays(self) -> tuple[jax.Array, ...]:
        if self.table is None or self.rows is None:
            return self.y0, self.times, self.params, self.weights
        return self.y0, self.times, self.params, self.weights, self.table, self.rows


def prepare_inputs(
    y0: ArrayLike,
    t_span: ArrayLike,
    params: Params,
    settings: SolveSettings,
    spec: SensitivitySpec | None,
    table: jax.Array | None = None,
    rows: jax.Array | None = None,
) -> EnsembleInputs:
    """Normalise a solve's arguments into the arrays the kernel reads.

    A shared ``t_span`` stays as it is. An ``(N, n_save)`` one, one grid per
    trajectory, flattens row by row, and also sets ``N`` when ``y0`` and
    ``params`` are both 1-D. With a ``spec`` the kernel integrates the joint
    ``[y, s_0, ...]`` system: ``y0`` arrives joint already, and this widens
    the error weights to match.
    """
    params = as_param_row(params)
    y0_arr, params_arr, n, n_vars = normalize_y0_params(y0, params)
    times = jnp.asarray(t_span, dtype=_precision.jnp_real())
    if times.ndim not in (1, 2):
        raise ValueError(
            f"t_span must be (n_save,) or (N, n_save), got shape {times.shape}"
        )
    time_rows = 1
    if times.ndim == 2 and times.shape[0] == 1:
        times = times[0]
    elif times.ndim == 2:
        if n == 1 and jnp.ndim(y0) == 1 and jnp.ndim(params) == 1:
            n = times.shape[0]
            y0_arr = jnp.broadcast_to(y0_arr, (n, y0_arr.shape[1]))
            params_arr = jnp.broadcast_to(params_arr, (n, params_arr.shape[1]))
        elif times.shape[0] != n:
            raise ValueError(
                f"t_span has {times.shape[0]} rows, the ensemble {n} trajectories"
            )
        time_rows = n
        times = times.reshape(-1)
    if spec is not None:
        n_vars = spec.n_vars  # y0 is the joint [y, dy0_0, ...]
    # One row shared by the ensemble is broadcast on the device: an (N, n_vars) copy
    # made on the host crosses to the device on every call.
    shared = settings.error_weights is None or np.ndim(settings.error_weights) == 1
    weights = build_error_weights(settings.error_weights, 1 if shared else n, n_vars)
    if spec is not None:
        weights = augmented_error_weights(weights, spec)
    return EnsembleInputs(
        y0=y0_arr,
        times=times,
        params=params_arr,
        weights=jnp.broadcast_to(jnp.asarray(weights), (n, weights.shape[1])),
        n_system=n_vars if spec is None else spec.n_aug,
        time_rows=time_rows,
        table=None if table is None else jnp.asarray(table, _precision.jnp_real()),
        # a reader's row of every upstream, (N, n_upstreams)
        rows=None if table is None else jnp.asarray(rows, jnp.int32).reshape(n, -1),
    )


def ensemble_ffi_call(
    launch: CudaLaunch | CpuLaunch | HipLaunch,
    inputs: EnsembleInputs,
    settings: SolveSettings,
    *,
    n_save_hist: int,
    hook_size: int,
    node_shape: tuple[int, int] | None = None,
) -> tuple[jax.Array, ...]:
    """Launch a solver kernel from JAX and return its outputs.

    Args:
        n_save_hist: The history's time extent: the number of save times, or
            1 for a kernel that keeps only the final state.
        hook_size: The width of the save hook's per-trajectory output rows,
            at least 1.
        node_shape: ``(capacity, width)`` of the nodes a kernel that
            publishes outputs writes per trajectory, or ``None``.

    Returns:
        ``(hist, accepted, rejected, loop, hook_out)``: ``hist`` is ``(N,
        n_save_hist, n_system)``, the counters ``(N,)`` and ``hook_out``
        ``(N, hook_size)``. With ``node_shape``, then the nodes, ``(N,
        capacity, width)``, and their count per trajectory, ``(N,)``.
    """
    n = inputs.n
    int_spec = jax.ShapeDtypeStruct((n,), jnp.int32)
    output_specs = (
        jax.ShapeDtypeStruct((n, n_save_hist, inputs.n_system), _precision.jnp_real()),
        int_spec,
        int_spec,
        int_spec,
        jax.ShapeDtypeStruct((n, hook_size), _precision.jnp_real()),
    )
    if node_shape is not None:
        output_specs += (
            jax.ShapeDtypeStruct((n, *node_shape), _precision.jnp_real()),
            int_spec,
        )
    return ffi_abi_call(
        launch,
        inputs.arrays,
        output_specs,
        input_kinds=solver_input_kinds(inputs.table is not None),
        scalar_f64_values=(settings.dt0, settings.rtol, settings.atol),
        scalar_i32_values=(settings.max_steps, inputs.time_rows),
    )


def _broadcast_for_vmap(
    arg: ArrayLike, is_batched: bool, axis_size: int, name: str
) -> jax.Array:
    arr = jnp.asarray(arg)
    if is_batched:
        if arr.ndim != 2:
            raise NotImplementedError(
                f"vmap over an already-ensembled {name} is not supported; "
                "call the solver with batched y0/params directly instead."
            )
        if arr.shape[0] != axis_size:
            raise ValueError(
                f"batched {name} has leading axis {arr.shape[0]}, expected {axis_size}"
            )
        return arr
    if arr.ndim != 1:
        raise NotImplementedError(
            f"vmap with unbatched ensemble-shaped {name} is not supported; "
            "call the solver with batched y0/params directly instead."
        )
    return jnp.broadcast_to(arr, (axis_size,) + arr.shape)


def make_custom_vmap_solver(
    solve_impl: Callable[..., RawOutput],
) -> custom_vmap:
    """Wrap a solver so an outer ``jax.vmap`` becomes one ensemble launch.

    ``solve_impl(y0, t_span, params)`` returns a :data:`RawOutput`, every
    array of it with a leading trajectory axis. The batching rule handles a
    ``vmap`` of single-trajectory solves over ``y0``, ``params`` or both, and
    runs it as one ensemble solve. A batched ``t_span`` gives each trajectory
    its own save times.

    Raises:
        NotImplementedError: If the mapped ``y0``, ``params`` or ``t_span`` is
            already an ensemble.
    """

    @custom_vmap
    def _solve(y0, t_span, params) -> RawOutput:
        return solve_impl(jnp.asarray(y0), jnp.asarray(t_span), jnp.asarray(params))

    @_solve.def_vmap
    def _solve_vmap(
        axis_size: int, in_batched, y0, t_span, params
    ) -> tuple[RawOutput, object]:
        y0_batched, t_span_batched, params_batched = in_batched
        if t_span_batched:
            # one grid per trajectory, (axis_size, n_save)
            t_span = _broadcast_for_vmap(t_span, True, axis_size, "t_span")

        y0_arr = _broadcast_for_vmap(y0, y0_batched, axis_size, "y0")
        params_arr = _broadcast_for_vmap(params, params_batched, axis_size, "params")
        result = solve_impl(y0_arr, jnp.asarray(t_span), params_arr)
        # Each mapped solve is an ensemble of one, so its outputs keep a
        # trajectory axis of length 1 behind the vmap axis.
        out = jax.tree_util.tree_map(lambda x: x[:, None], result)
        return out, jax.tree_util.tree_map(lambda _: True, out)

    return _solve


def _ensemble_rows(
    arr: jax.Array, is_batched: bool, axis_size: int, n: int, name: str
) -> jax.Array:
    """Flatten a mapped argument to ``(axis_size * n, k)``, row ``b * n + i``.

    Unmapped it is ``(k,)`` or ``(n, k)``, and mapped it has ``axis_size``
    in front of that.
    """
    base = arr.ndim - int(is_batched)
    if base not in (1, 2) or (base == 2 and arr.shape[-2] != n):
        raise ValueError(
            f"{name} must be (k,) or ({n}, k) under each vmap; got shape {arr.shape}"
        )
    k = arr.shape[-1]
    if is_batched and base == 2:
        return arr.reshape(axis_size * n, k)
    if is_batched:
        return jnp.repeat(arr, n, axis=0)
    if base == 2:
        return jnp.tile(arr, (axis_size, 1))
    return jnp.broadcast_to(arr, (axis_size * n, k))


def make_directional_solver(
    run_for: Callable[..., Callable[..., RawOutput]],
    n_vars: int,
    n_columns: int | None = None,
    *,
    max_directions_per_thread: int | None = None,
) -> DirectionalSolver:
    """Wrap the directional launches so ``vmap`` over directions adds columns.

    ``run_for(n_dirs, copies)(y0, t_span, params)`` launches the joint system
    of a :class:`~modax._sensitivity.SensitivitySpec`: ``y0`` holds ``[y,
    dy0_0, ...]`` and ``params`` the row ``(p, dp_0, ...)``, for an ensemble
    whose trajectories ``copies`` repeats. The returned solver takes ``(y0,
    t_span, params, dy0, dparams)`` with the tangents' directions on the
    axis before last, and returns the :data:`RawOutput` and the tangents of
    the history and the quantities, ``(N, n_save, n_dirs, n)``.

    ``jax.jacfwd`` maps the solver over directions with the primals fixed.
    The batching rule folds the mapped axis into the direction axis and
    launches once: each trajectory stays one thread, which integrates its
    state and a column per direction. The primal output is that launch's
    and stays unmapped, as ``jacfwd`` requires. Mapped primals are other
    trajectories, and they flatten into the ensemble.

    With ``max_directions_per_thread`` a thread integrates at most that many
    columns. The directions then split into groups of one width, the last
    padded with zero directions, and each group runs in a thread of its own
    beside a copy of its trajectory, all in one launch.

    ``n_columns`` is how many inputs of one trajectory move. More directions
    than that cannot all be independent: ``jax.jacfwd`` over the
    per-trajectory parameters of an ensemble sends every trajectory a
    direction per trajectory, nearly all of them zero for it, and the rule
    raises instead of integrating them.
    """

    @functools.cache
    def solver(n_dirs: int, copies: int = 1):
        run = run_for(n_dirs, copies)

        def impl(y0, t_span, params, dy0, dparams):
            lead = jnp.broadcast_shapes(y0.shape[:-1], dy0.shape[:-2])
            start = jnp.broadcast_to(dy0, lead + dy0.shape[-2:])
            row_shape = jnp.broadcast_shapes(params.shape[:-1], dparams.shape[:-2])
            moved = jnp.broadcast_to(dparams, row_shape + dparams.shape[-2:])
            hist, quantities, stats = run(
                jnp.concatenate(
                    [
                        jnp.broadcast_to(y0, lead + y0.shape[-1:]),
                        start.reshape(lead + (-1,)),
                    ],
                    axis=-1,
                ),
                t_span,
                jnp.concatenate(
                    [
                        jnp.broadcast_to(params, row_shape + params.shape[-1:]),
                        moved.reshape(row_shape + (-1,)),
                    ],
                    axis=-1,
                ),
            )
            primal = (
                hist[..., :n_vars],
                None if quantities is None else quantities[:, :, :1],
                stats,
            )
            tangent = (
                hist[..., n_vars:].reshape(hist.shape[:-1] + (n_dirs, n_vars)),
                None if quantities is None else quantities[:, :, 1:],
            )
            return primal, tangent

        @custom_vmap
        def _solve(y0, t_span, params, dy0, dparams):
            real = _precision.jnp_real()
            return impl(
                jnp.asarray(y0, dtype=real),
                jnp.asarray(t_span),
                jnp.asarray(params, dtype=real),
                jnp.asarray(dy0, dtype=real),
                jnp.asarray(dparams, dtype=real),
            )

        @_solve.def_vmap
        def _solve_vmap(axis_size, in_batched, y0, t_span, params, dy0, dparams):
            y0, t_span, params, dy0, dparams = (
                jnp.asarray(a) for a in (y0, t_span, params, dy0, dparams)
            )
            if not any(in_batched[:3]):
                return _more_directions(
                    axis_size, in_batched[3:], y0, t_span, params, dy0, dparams
                )
            # Other trajectories: flatten the mapped axis into the ensemble,
            # the tangents with their directions folded into the last axis.
            tangents = [t.reshape(t.shape[:-2] + (-1,)) for t in (dy0, dparams)]
            arrays = [y0, t_span, params, *tangents]
            batched = list(in_batched)
            bases = [a.ndim - int(b) for a, b in zip(arrays, batched)]
            sizes = {a.shape[-2] for a, base in zip(arrays, bases) if base == 2}
            if len(sizes) > 1:
                raise ValueError(f"the mapped solve's arguments disagree on N: {sizes}")
            n = sizes.pop() if sizes else 1
            names = ("y0", "t_span", "params", "the y0 tangent", "the params tangent")
            flat = [
                _ensemble_rows(a, b, axis_size, n, name)
                for a, b, name in zip(arrays, batched, names)
            ]
            if not batched[1] and bases[1] == 1:
                flat[1] = t_span  # one save grid for every trajectory
            flat[3] = flat[3].reshape(-1, n_dirs, dy0.shape[-1])
            flat[4] = flat[4].reshape(-1, n_dirs, dparams.shape[-1])
            # Through the wrapped solver, so an outer vmap maps this launch too.
            out = (differentiable if copies == 1 else _solve)(*flat)
            out = jax.tree_util.tree_map(
                lambda x: x.reshape((axis_size, n) + x.shape[1:]), out
            )
            return out, jax.tree_util.tree_map(lambda _: True, out)

        def _more_directions(axis_size, in_batched, y0, t_span, params, dy0, dparams):
            """The mapped axis as ``axis_size`` times the directions of the same trajectories."""
            total = axis_size * n_dirs
            dy0, dparams = (
                fold_directions(d, b, axis_size)
                for d, b in zip((dy0, dparams), in_batched)
            )
            # one trajectory may sit under more directions than it has inputs (a
            # function of several parameters that hands it one): the columns
            # past its own are then few, and no ensemble multiplies them
            ensemble = max(
                [a.shape[0] for a in (y0, params) if a.ndim == 2]
                + [d.shape[0] for d in (dy0, dparams) if d.ndim == 3]
                + [1]
            )
            if n_columns is not None and total > n_columns and ensemble > 1:
                raise ValueError(
                    f"this derivative asks a modax solve for {total} directions, "
                    f"but only {n_columns} of each trajectory's inputs move, so "
                    "every trajectory would integrate a column per direction, "
                    "most of them zero. jax.jacfwd over an ensemble's "
                    "per-trajectory parameters does this: map over the "
                    "trajectories outside the derivative instead, "
                    "jax.vmap(jax.jacfwd(f)), so each jacfwd sees one "
                    "trajectory's inputs"
                )
            primal, tangent = _along(y0, t_span, params, dy0, dparams)
            tangent = unfold_tangents(tangent, axis_size, n_dirs)
            return (primal, tangent), (
                jax.tree_util.tree_map(lambda _: False, primal),
                jax.tree_util.tree_map(lambda _: True, tangent),
            )

        # The launch takes its directions as data, so its own derivative is
        # another launch: one more direction, and every tangent's derivative
        # along it. The rule sits outside custom_vmap, as the solve's does.
        @jax.custom_jvp
        def differentiable(y0, t_span, params, dy0, dparams):
            return _solve(y0, t_span, params, dy0, dparams)

        @functools.partial(differentiable.defjvp, symbolic_zeros=True)
        def second_rule(primals, tangents):
            y0, t_span, params, dy0, dparams = primals
            if not isinstance(tangents[1], SymbolicZero):
                raise NotImplementedError(
                    "differentiating a modax solve with respect to t_span is not supported"
                )
            moving = [
                t
                for i, t in enumerate(tangents)
                if i != 1 and not isinstance(t, SymbolicZero)
            ]
            if not moving:
                out = _solve(*primals)
                return out, jax.tree_util.tree_map(_zero_tangent, out)
            if _reverse_mode(moving):
                raise NotImplementedError(REVERSE_OVER_DERIVATIVE)
            real = _precision.jnp_real()

            def held(t, like):
                like = jnp.asarray(like)
                if isinstance(t, SymbolicZero):
                    return jnp.zeros(like.shape, real)
                return jnp.asarray(t, real)

            out, (d_primal, d_tangent) = second(n_dirs, 1)(
                y0,
                t_span,
                params,
                dy0,
                dparams,
                held(tangents[0], y0)[..., None, :],
                held(tangents[2], params)[..., None, :],
                held(tangents[3], dy0)[..., None, :],
                held(tangents[4], dparams)[..., None, :],
            )
            return out, _one_outer(out, d_primal, d_tangent)

        # a group's replicas are launched by the rules alone, never differentiated
        return differentiable if copies == 1 else _solve

    @functools.cache
    def launch_second(n_in: int, n_out: int, copies: int = 1):
        """The launch along ``n_in`` directions, ``n_out`` more, and every pair of the two."""
        run = run_for(n_in + n_out, copies, second_order_pairs(n_in, n_out))

        def impl(y0, t_span, params, dy0, dparams, oy0, oparams, ddy0, ddparams):
            def joint(x, d, o, dd):
                lead = jnp.broadcast_shapes(
                    x.shape[:-1], d.shape[:-2], o.shape[:-2], dd.shape[:-3]
                )
                return jnp.concatenate(
                    [jnp.broadcast_to(x, lead + x.shape[-1:])]
                    + [
                        jnp.broadcast_to(a, lead + a.shape[-core:]).reshape(
                            lead + (-1,)
                        )
                        for a, core in ((d, 2), (o, 2), (dd, 3))
                    ],
                    axis=-1,
                )

            hist, quantities, stats = run(
                joint(y0, dy0, oy0, ddy0),
                t_span,
                joint(params, dparams, oparams, ddparams),
            )
            columns = hist.reshape(hist.shape[:-1] + (-1, n_vars))
            return split_second_order(columns, quantities, stats, n_in, n_out)

        return impl

    @functools.cache
    def second(n_in: int, n_out: int):
        """``(primals, directions, outer directions, seeds)`` to the launch and its derivative along the outer ones."""

        @custom_vmap
        def _second(*args):
            real = _precision.jnp_real()
            y0, t_span, params, *rest = args
            return _along_second(
                jnp.asarray(y0, real),
                jnp.asarray(t_span),
                jnp.asarray(params, real),
                *(jnp.asarray(a, real) for a in rest),
            )

        @_second.def_vmap
        def _second_vmap(axis_size, in_batched, *args):
            args = [jnp.asarray(a) for a in args]
            y0, t_span, params, dy0, dparams, oy0, oparams, ddy0, ddparams = args
            primals, inner, outer = (
                any(in_batched[:3]),
                any(in_batched[3:5]),
                any(in_batched[5:7]),
            )
            if not primals and inner and not outer:
                # more inner directions of the same trajectories
                out = second(axis_size * n_in, n_out)(
                    y0,
                    t_span,
                    params,
                    fold_directions(dy0, in_batched[3], axis_size),
                    fold_directions(dparams, in_batched[4], axis_size),
                    oy0,
                    oparams,
                    fold_pairs(ddy0, in_batched[7], axis_size, outer=False),
                    fold_pairs(ddparams, in_batched[8], axis_size, outer=False),
                )
                (primal, tangent), (d_primal, d_tangent) = out
                tangent = unfold_tangents(tangent, axis_size, n_in)
                d_tangent = unfold_tangents(d_tangent, axis_size, n_in)
                return ((primal, tangent), (d_primal, d_tangent)), _batched_like(
                    ((primal, False), (tangent, True)),
                    ((d_primal, False), (d_tangent, True)),
                )
            if not primals and outer and not inner:
                # more outer directions
                out = second(n_in, axis_size * n_out)(
                    y0,
                    t_span,
                    params,
                    dy0,
                    dparams,
                    fold_directions(oy0, in_batched[5], axis_size),
                    fold_directions(oparams, in_batched[6], axis_size),
                    fold_pairs(ddy0, in_batched[7], axis_size, outer=True),
                    fold_pairs(ddparams, in_batched[8], axis_size, outer=True),
                )
                (primal, tangent), (d_primal, d_tangent) = out
                d_primal = unfold_tangents(d_primal, axis_size, n_out)
                d_tangent = unfold_outer(d_tangent, axis_size, n_out)
                return ((primal, tangent), (d_primal, d_tangent)), _batched_like(
                    ((primal, False), (tangent, False)),
                    ((d_primal, True), (d_tangent, True)),
                )
            # Other trajectories, each with its own directions: flatten the
            # mapped axis into the ensemble.
            cores = (1, 1, 1, 2, 2, 2, 2, 3, 3)
            shapes = [a.shape[a.ndim - core :] for a, core in zip(args, cores)]
            arrays = [
                a.reshape(a.shape[: a.ndim - core] + (-1,))
                for a, core in zip(args, cores)
            ]
            bases = [a.ndim - int(b) for a, b in zip(arrays, in_batched)]
            sizes = {a.shape[-2] for a, base in zip(arrays, bases) if base == 2}
            if len(sizes) > 1:
                raise ValueError(f"the mapped solve's arguments disagree on N: {sizes}")
            n = sizes.pop() if sizes else 1
            flat = [
                _ensemble_rows(a, b, axis_size, n, f"argument {i}")
                for i, (a, b) in enumerate(zip(arrays, in_batched))
            ]
            if not in_batched[1] and bases[1] == 1:
                flat[1] = t_span  # one save grid for every trajectory
            flat = [
                a if i < 3 else a.reshape((-1,) + shape)
                for i, (a, shape) in enumerate(zip(flat, shapes))
            ]
            out = _second(*flat)
            out = jax.tree_util.tree_map(
                lambda x: x.reshape((axis_size, n) + x.shape[1:]), out
            )
            return out, jax.tree_util.tree_map(lambda _: True, out)

        return _second

    def _along_second(y0, t_span, params, dy0, dparams, oy0, oparams, ddy0, ddparams):
        """The second-order launch, in threads of one outer direction and as many inner ones as ``max_directions_per_thread`` columns hold."""
        n_in, n_out = dy0.shape[-2], oy0.shape[-2]
        if max_directions_per_thread is None:
            return launch_second(n_in, n_out)(
                y0, t_span, params, dy0, dparams, oy0, oparams, ddy0, ddparams
            )
        width = second_order_width(max_directions_per_thread, n_in)
        inner = -(-n_in // width)
        copies = inner * n_out
        n = max(
            [a.shape[0] for a in (y0, params) if a.ndim == 2]
            + [d.shape[0] for d in (dy0, dparams, oy0, oparams) if d.ndim == 3]
            + [d.shape[0] for d in (ddy0, ddparams) if d.ndim == 4]
            + [t_span.shape[0] if t_span.ndim == 2 else 1]
        )
        spare = inner * width - n_in

        def copied(a):
            return jnp.repeat(jnp.broadcast_to(a, (n, a.shape[-1])), copies, axis=0)

        def inner_of(d):
            # (..., n_in, k) to (n * copies, width, k), row i * copies + g * n_out + j
            d = jnp.broadcast_to(d, (n,) + d.shape[-2:])
            d = jnp.pad(d, ((0, 0), (0, spare), (0, 0)))
            d = d.reshape(n, inner, 1, width, d.shape[-1])
            d = jnp.broadcast_to(d, (n, inner, n_out, width, d.shape[-1]))
            return d.reshape(n * copies, width, d.shape[-1])

        def outer_of(d):
            d = jnp.broadcast_to(d, (n,) + d.shape[-2:])
            d = jnp.broadcast_to(
                d.reshape(n, 1, n_out, 1, d.shape[-1]),
                (n, inner, n_out, 1, d.shape[-1]),
            )
            return d.reshape(n * copies, 1, d.shape[-1])

        def pairs_of(d):
            d = jnp.broadcast_to(d, (n,) + d.shape[-3:])
            d = jnp.pad(d, ((0, 0), (0, spare), (0, 0), (0, 0)))
            d = d.reshape(n, inner, width, n_out, d.shape[-1])
            d = jnp.transpose(d, (0, 1, 3, 2, 4))
            return d.reshape(n * copies, width, 1, d.shape[-1])

        times = copied(t_span) if t_span.ndim == 2 and t_span.shape[0] > 1 else t_span
        (primal, tangent), (d_primal, d_tangent) = launch_second(width, 1, copies)(
            copied(y0),
            times,
            copied(params),
            inner_of(dy0),
            inner_of(dparams),
            outer_of(oy0),
            outer_of(oparams),
            pairs_of(ddy0),
            pairs_of(ddparams),
        )

        def grid(x):
            return x.reshape((n, inner, n_out) + x.shape[1:])

        def per_inner(x):
            # (n * copies, n_save, width, k) to (n, n_save, n_in, k)
            x = jnp.moveaxis(grid(x)[:, :, 0], 1, 2)
            return x.reshape(x.shape[:2] + (inner * width,) + x.shape[4:])[:, :, :n_in]

        def per_outer(x):
            # (n * copies, n_save, 1, k) to (n, n_save, n_out, k)
            return jnp.moveaxis(grid(x)[:, 0, :, :, 0], 1, 2)

        def per_pair(x):
            # (n * copies, n_save, width, 1, k) to (n, n_save, n_in, n_out, k)
            x = jnp.transpose(grid(x)[:, :, :, :, :, 0], (0, 3, 1, 4, 2, 5))
            return x.reshape(x.shape[:2] + (inner * width,) + x.shape[4:])[:, :, :n_in]

        tree_map = jax.tree_util.tree_map
        return (
            (tree_map(lambda x: x[::copies], primal), tree_map(per_inner, tangent)),
            (tree_map(per_outer, d_primal), tree_map(per_pair, d_tangent)),
        )

    def _along(y0, t_span, params, dy0, dparams):
        """The tangents along ``total`` directions, ``(..., total, k)``, in groups of at most ``max_directions_per_thread``."""
        total = dy0.shape[-2]
        groups = 1
        if max_directions_per_thread is not None:
            groups = -(-total // max_directions_per_thread)
        if groups == 1:
            return solver(total)(y0, t_span, params, dy0, dparams)
        width = -(-total // groups)
        spare = groups * width - total
        if spare:
            dy0, dparams = (
                jnp.concatenate(
                    [d, jnp.zeros(d.shape[:-2] + (spare, d.shape[-1]), d.dtype)],
                    axis=-2,
                )
                for d in (dy0, dparams)
            )
        return _replicated(y0, t_span, params, dy0, dparams, groups, width, total)

    def _replicated(y0, t_span, params, dy0, dparams, groups, width, total):
        """A thread per trajectory and group: copy ``g`` of trajectory ``i`` is row ``i * groups + g``."""
        n = max(
            [a.shape[0] for a in (y0, params) if a.ndim == 2]
            + [d.shape[0] for d in (dy0, dparams) if d.ndim == 3]
            + [t_span.shape[0] if t_span.ndim == 2 else 1]
        )

        def copied(a):
            return jnp.repeat(jnp.broadcast_to(a, (n, a.shape[-1])), groups, axis=0)

        def grouped(d):
            # (..., groups * width, k) to (n * groups, width, k)
            return jnp.broadcast_to(d, (n,) + d.shape[-2:]).reshape(
                n * groups, width, d.shape[-1]
            )

        times = copied(t_span) if t_span.ndim == 2 and t_span.shape[0] > 1 else t_span
        primal, tangent = solver(width, groups)(
            copied(y0), times, copied(params), grouped(dy0), grouped(dparams)
        )
        # Every copy integrates the primal; the first of each trajectory's
        # is its value.
        primal = jax.tree_util.tree_map(lambda x: x[::groups], primal)
        # (n * groups, n_save, width, k) back to (n, n_save, total, k)
        tangent = jax.tree_util.tree_map(
            lambda x: jnp.moveaxis(x.reshape((n, groups) + x.shape[1:]), 1, 2).reshape(
                (n, x.shape[1], groups * width) + x.shape[3:]
            )[:, :, :total],
            tangent,
        )
        return primal, tangent

    return solver(1)
