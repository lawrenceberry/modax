"""``modax.solve``: the one entry point, from the arguments to the kernel launch."""

from __future__ import annotations

import functools
import gc
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from modax._generated import (
    System,
    make_generated_kernel,
    make_graph_kernel,
    one_table_eval_fn,
    state_outputs,
    table_eval_fn,
    tail_fn,
)
from modax._jax_common import (
    ensemble_ffi_call,
    make_custom_vmap_solver,
    make_directional_solver,
    prepare_inputs,
)
from modax._jax_numba_custom_call import (
    CpuLaunch,
    CudaLaunch,
    HipLaunch,
    make_launch,
)
from modax._methods import Auto, Method, Rodas5P, Tsit5
from modax._numba_common import (
    HookedOutput,
    OdeFn,
    SaveHook,
    SolveOutput,
    SolverStats,
    SolveSettings,
    solver_argtypes,
)
from modax._options import DEFAULT_TRAJECTORIES_PER_BLOCK, KernelOptions
from modax._params import Params, param_leaves, param_width
from modax._rodas5P import dense_lu_solver
from modax._sensitivity import (
    DirectionalSolver,
    SensErrorControl,
    SensitivitySpec,
    check_error_control,
    make_sensitivity_solver,
    quantity_count,
)
from modax._sensitivity import clear_caches as clear_sensitivity_caches
from modax._sparse_direct import sparse_direct_solver_for
from modax._sparsity import Pattern, normalize_sparsity
from modax._target import TARGET

if TYPE_CHECKING:
    from modax._sparsity import Sparsity


def solve(
    ode_fn: OdeFn,
    y0: ArrayLike,
    t_span: ArrayLike,
    params: Params,
    *,
    method: Method | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    first_step: float | None = None,
    max_steps: int = 100000,
    error_weights: ArrayLike | None = None,
    return_stats: bool = False,
    sparsity: Sparsity | None = None,
    sens_error_control: SensErrorControl = True,
    max_directions_per_thread: int | None = None,
    save_hook: SaveHook | None = None,
    save_history: bool = True,
    trajectories_per_block: int | None = None,
    max_registers: int | None = None,
    cache: bool = False,
) -> SolveOutput | HookedOutput:
    """Integrate an ensemble of ODE trajectories.

    ``method`` picks the stepper: :class:`~modax.Rodas5P` (the default),
    :class:`~modax.Tsit5`, or :class:`~modax.Auto`, which switches between
    them. The method object holds its own numerical options, and the
    arguments here cover the problem and the launch.

    A list of :class:`~modax.Block` in place of ``ode_fn`` solves a graph of
    systems together, each reading the outputs of the blocks it names: a
    background that many trajectories share, integrated once per distinct
    background, and the perturbations that read it. A block's outputs are
    its save hook's quantities, or its state without a hook. It publishes
    them at every step it accepts, and its readers' callbacks take them at
    ``t`` as a fourth argument. ``y0`` and ``error_weights`` then hold one
    entry per block, ``params`` is shared, and the solve returns a tuple of
    what each block alone would return. The method, sparsity, save hook and
    history flag belong to each block.

    The solve is ``jit``-traceable, and an outer ``jax.vmap`` becomes one
    larger ensemble launch. ``jax.jvp`` and ``jax.jacfwd`` differentiate it
    with respect to ``y0`` and ``params`` by integrating the
    forward-sensitivity system with the state, one column along each
    tangent: ``jax.jvp`` costs one column whatever the number of parameters,
    and ``jax.jacfwd`` one column per direction. Reverse mode (``jax.grad``,
    ``jax.vjp`` and the rest) integrates a column per moving input, as
    ``jax.jacfwd`` does, and transposes the resulting Jacobian: it costs
    what forward mode costs, and ``jit`` must sit outside it. A trajectory
    and its directions share one thread, unless ``max_directions_per_thread``
    spreads them over replicas. Derivatives pass through blocks in both
    modes, a parameter both blocks read counting once.

    Args:
        ode_fn: The right-hand side ``(y, t, p) -> tuple`` of scalars. A
            plain function is ``cuda.jit``-ed for you. See Writing ODE
            callbacks. Or a list of :class:`~modax.Block`, each reading the
            blocks it names.
        y0: Initial state, ``(n_vars,)`` or ``(*batch, n_vars)``. Every
            trajectory shares a 1-D state. With blocks, a tuple of one per
            block.
        t_span: Save times, ``(n_save,)`` shared by the ensemble or
            ``(*batch, n_save)`` with one increasing row per trajectory. A
            row's first entry is where that trajectory starts and its last
            where it stops, so trajectories can start and end at times of
            their own. Not differentiable.
        params: Parameters: an array, ``(n_params,)`` or ``(*batch,
            n_params)``, or a pytree of them (a tuple, a dict) whose leaves
            are ``()``, ``(k,)`` or ``(*batch, k)`` and concatenate, in
            ``jax.tree.leaves`` order, into the row ``ode_fn`` sees. The
            ensemble's batch shape is the broadcast of the batch shapes of
            ``y0``, ``params`` and ``t_span``, so an ensemble may be
            ``(N,)`` or any shape, and a 1-D input is shared by all of it.
        method: :class:`~modax.Rodas5P` (``None`` means ``Rodas5P()``),
            :class:`~modax.Tsit5` or :class:`~modax.Auto`.
        rtol: Relative tolerance of the weighted RMS error norm.
        atol: Absolute tolerance of the weighted RMS error norm.
        first_step: The first step size. ``None`` (or a non-positive value)
            starts each trajectory from ``1e-6`` of its own integration
            window.
        max_steps: Attempted steps a trajectory may take before it stops.
            Save times it did not reach hold its final state.
        error_weights: Per-component weights of the error norm, ``(n_vars,)``
            or ``(N, n_vars)``. A zero takes a component out of step-size
            control. With blocks, a tuple of one per block.
        return_stats: Also return a dict of per-trajectory step counters,
            ``accepted_steps``, ``rejected_steps`` and ``loop_steps``, each
            ``(N,)``.
        sparsity: The Jacobian's pattern: an ``(n_vars, n_vars)`` mask, a
            scipy sparse matrix, or an ``(nnz, 2)`` array of ``(row, col)``
            pairs. It must cover every structural nonzero. Rodas5P colours the
            Jacobian's columns (one AD sweep per colour, not per column) and
            compiles a sparse direct LU for the pattern. Tsit5 forms no
            Jacobian and ignores it.
        sens_error_control: Hold the sensitivities to the tolerance too, when
            differentiated. ``False`` takes them out of step-size control, so
            the joint solve takes the plain solve's steps. ``True`` applies
            ``atol`` to a sensitivity as it stands, in the units of the
            state over the parameter's, which leaves one much smaller than
            the state unresolved. ``"scaled"`` applies it relative to
            the size of each direction's own sensitivities, and needs no
            weight per parameter.
        max_directions_per_thread: The most directions one thread
            integrates when the solve is differentiated. ``None`` puts every
            direction in its trajectory's thread. An integer splits the
            directions into groups of at most that many, each in a thread of
            its own beside a copy of the trajectory, so a small ensemble's
            directions run side by side. Every copy repeats the primal.
        save_hook: A function ``(y, t, p) -> tuple`` of quantities to keep
            at every save time, shaped like ``ode_fn`` and compiled the same way. The solve returns ``(history, quantities)``, the quantities
            ``(N, n_save, n_out)`` with ``n_out`` the length of the tuple the
            hook returns. They are differentiable like the history.
        save_history: ``False`` keeps only the final state, for a hook that
            consumes the saves itself.
        trajectories_per_block: Trajectories per CUDA block, one per thread.
            ``None`` means a warp, since trajectories step adaptively and
            divergence within a warp costs nothing.
        max_registers: A cap on the kernel's registers per thread.
        cache: Keep the compiled kernel on disk, keyed by everything that
            built it, so a later process loads it.

    Returns:
        The integration history, ``(*batch, n_save, n_vars)``, with
        ``batch`` the ensemble's shape, ``(N,)`` for 2-D inputs. With
        ``return_stats``, ``(history, stats)``. With a save hook,
        ``(history, quantities)`` or ``(history, quantities, stats)``. With
        blocks, a tuple of that per block.

    Raises:
        TypeError: If ``method`` is not a Rodas5P, Tsit5 or Auto, or a
            ``save_hook`` does not return a tuple of numbers.
        ValueError: If ``t_span``'s rows disagree with the ensemble,
            ``save_history=False`` comes without a hook,
            ``max_directions_per_thread`` is below 1, or the batch shapes of
            ``y0``, ``params`` and ``t_span`` do not broadcast.
    """
    if max_directions_per_thread is not None and max_directions_per_thread < 1:
        raise ValueError(
            "max_directions_per_thread must be at least 1, got "
            f"{max_directions_per_thread}"
        )
    if isinstance(ode_fn, (list, tuple)):
        if not (
            method is None and sparsity is None and save_hook is None and save_history
        ):
            raise ValueError(
                "a solve of blocks takes method, sparsity, save_hook and "
                "save_history on each modax.Block"
            )
        from modax._blocks import solve_blocks

        return cast(
            Any,
            solve_blocks(
                ode_fn,
                cast(Any, y0),
                t_span,
                params,
                rtol=rtol,
                atol=atol,
                first_step=first_step,
                max_steps=max_steps,
                error_weights=cast(Any, error_weights),
                return_stats=return_stats,
                sens_error_control=sens_error_control,
                max_directions_per_thread=max_directions_per_thread,
                trajectories_per_block=trajectories_per_block,
                max_registers=max_registers,
                cache=cache,
            ),
        )
    check_error_control(sens_error_control)
    method = Rodas5P() if method is None else method
    if not isinstance(method, (Rodas5P, Tsit5, Auto)):
        raise TypeError(f"method must be Rodas5P, Tsit5 or Auto, got {method!r}")
    if save_hook is None and not save_history:
        raise ValueError("save_history=False needs a save_hook to consume the saves")
    n_vars = int(jnp.shape(y0)[-1])
    n_params = param_width(params)
    n_hook = 0
    if save_hook is not None:
        # Typed here, on the host, so a hook of the wrong shape fails before
        # any tracing does.
        n_hook = quantity_count(save_hook, n_vars, n_params)
    # Normalised here because the kernel builders cache on it, and a pattern
    # has to arrive as the same hashable value twice.
    pattern = None if sparsity is None else normalize_sparsity(sparsity, n_vars)
    system = _system(ode_fn, n_vars, pattern, save_hook, n_hook)
    options = KernelOptions(
        method=method,
        trajectories_per_block=(
            DEFAULT_TRAJECTORIES_PER_BLOCK
            if trajectories_per_block is None
            else int(trajectories_per_block)
        ),
        max_registers=max_registers,
        save_history=bool(save_history),
        cache=bool(cache),
    )
    leaves = param_leaves(params)
    batch, y0, t_span, leaves, error_weights = _flatten_batch(
        y0, t_span, leaves, error_weights
    )
    settings = SolveSettings(rtol, atol, first_step, max_steps, error_weights)
    counted = return_stats

    # The JVP rule wraps the vmap-aware solvers rather than the other way
    # round: custom_vmap's own JVP path instantiates symbolic zeros, which is
    # what tells the rule which inputs move.
    primal_solver = make_custom_vmap_solver(
        functools.partial(
            _run,
            system,
            options=options,
            settings=settings,
            return_stats=counted,
        )
    )

    def directional(n_columns: int | None) -> DirectionalSolver:
        # The kernel integrates a column per direction, seeded with that
        # direction's window of the parameter row.
        def run_for(n_dirs: int, copies: int = 1, pairs=()):
            # ``copies`` repeats every trajectory, and so its error weights.
            # ``pairs`` adds second-order columns, for a derivative of the launch.
            weights = settings.error_weights
            if copies > 1 and weights is not None and np.ndim(weights) == 2:
                weights = np.repeat(np.asarray(weights), copies, axis=0)
            return functools.partial(
                _run,
                system,
                options=replace(
                    options,
                    spec=SensitivitySpec(
                        n_vars,
                        n_params,
                        n_dirs,
                        error_control=sens_error_control,
                        pairs=pairs,
                    ),
                ),
                settings=replace(settings, error_weights=weights),
                return_stats=counted,
            )

        return make_directional_solver(
            run_for,
            n_vars,
            n_columns,
            max_directions_per_thread=max_directions_per_thread,
        )

    hist, quantities, stats = make_sensitivity_solver(
        primal_solver,
        directional,
        n_vars,
        [leaf.shape[-1] for leaf in leaves],
    )(y0, t_span, *leaves)
    out: tuple[Any, ...] = (hist,)
    if quantities is not None:
        out += (quantities[:, :, 0],)  # the values alone: (N, n_save, n_out)
    if return_stats:
        out += (stats,)
    if len(batch) > 1:
        # the ensemble's own shape in place of its flat trajectory axis
        out = jax.tree_util.tree_map(lambda a: a.reshape(batch + a.shape[1:]), out)
    return cast(Any, out[0] if len(out) == 1 else out)


def _flatten_batch(
    y0: ArrayLike,
    t_span: ArrayLike,
    leaves: tuple[jax.Array, ...],
    error_weights: ArrayLike | None,
) -> tuple[tuple[int, ...], Any, Any, tuple[jax.Array, ...], Any]:
    """The ensemble's batch shape, and its inputs with that shape flattened to one axis.

    The batch shape is the broadcast of the leading shapes of ``y0``, the
    parameter leaves and ``t_span``, each ``()`` for a 1-D array. A 1-D
    ``y0``, leaf or ``t_span`` stays 1-D, shared by the ensemble, unless the
    batch shape has more than one axis, when ``y0`` and the leaves are
    broadcast and flattened to ``(N, ...)`` and a batched ``t_span`` with
    them.
    """

    def leading(a: Any, core: int) -> tuple[int, ...]:
        return tuple(jnp.shape(a)[:-core]) if jnp.ndim(a) > core else ()

    shapes = [leading(y0, 1), leading(t_span, 1), *(leading(a, 1) for a in leaves)]
    try:
        batch = tuple(jnp.broadcast_shapes(*shapes))
    except ValueError as e:
        if all(len(shape) <= 1 for shape in shapes):
            # the launch's own checks name which rows disagree
            return (), y0, t_span, leaves, error_weights
        raise ValueError(
            f"the batch shapes of y0, t_span and params do not broadcast: {shapes}"
        ) from e
    if len(batch) <= 1:
        return batch, y0, t_span, leaves, error_weights
    n = int(np.prod(batch))

    def flat(a: Any) -> jax.Array:
        return _flat(jnp.asarray(a), batch)

    y0 = flat(y0)
    leaves = tuple(flat(a) for a in leaves)
    if jnp.ndim(t_span) > 1:
        t_span = flat(t_span)
    if error_weights is not None and np.ndim(error_weights) > 1:
        w = np.asarray(error_weights)
        error_weights = np.broadcast_to(w, batch + w.shape[-1:]).reshape(
            (n,) + w.shape[-1:]
        )
    return batch, y0, t_span, leaves, error_weights


@functools.partial(jax.jit, static_argnums=1)
def _flat(a: jax.Array, batch: tuple[int, ...]) -> jax.Array:
    """``a`` broadcast to ``batch + a.shape[-1:]`` and flattened to ``(N, k)``, in one dispatch."""
    n = int(np.prod(batch))
    return jnp.broadcast_to(a, batch + a.shape[-1:]).reshape((n,) + a.shape[-1:])


@functools.cache
def _system(
    rhs: OdeFn,
    n: int,
    pattern: Pattern | None,
    hook: SaveHook | None,
    n_hook: int,
    outputs: SaveHook | None = None,
    n_outputs: int = 0,
    upstreams: tuple[int, ...] = (),
    dense_nodes: bool = False,
    save_states: tuple[int, ...] = (),
) -> System:
    """The generated kernel's system, the same object for the same arguments.

    The kernel builder caches on the system, so a fresh one would mean a
    fresh compile on every solve.
    """
    return System(
        rhs,
        n,
        pattern,
        hook,
        n_hook,
        outputs,
        n_outputs,
        upstreams,
        dense_nodes,
        save_states,
    )


def _run(
    system: System,
    y0: ArrayLike,
    t_span: ArrayLike,
    params: Params,
    table: jax.Array | None = None,
    rows: jax.Array | None = None,
    *,
    options: KernelOptions,
    settings: SolveSettings,
    return_stats: bool,
    capacity: int = 0,
) -> Any:
    """Launch the kernel once and return its :data:`~modax._sensitivity.RawOutput`.

    The quantities are ``(N, n_save, 1 + n_sens, n_out)``, each save's values
    and then their tangents along the spec's directions, or ``None`` without
    a hook. ``table`` and ``rows`` are a reader's: its upstream's nodes and
    each trajectory's row of them (:mod:`modax._blocks`). A system that publishes outputs
    returns ``(raw, nodes)`` instead, its nodes ``(N, capacity, (1 + n_sens)
    (1 + 2 m))`` in the layout of a reader's table.
    """
    reads = system.n_inputs > 0
    inputs = prepare_inputs(
        y0,
        t_span,
        params,
        settings,
        options.spec,
        table if reads else None,
        rows if reads else None,
    )
    spec = options.spec
    n_dirs = 1 + (spec.n_sens if spec is not None else 0)
    # The kernel builds its own hook from the system's quantities and reads the
    # rows' extent from the array, so one kernel serves any number of saves.
    n_out, n_kept = system.n_hook, inputs.n_save
    hook_size = n_out * n_dirs * n_kept
    launch = _make_jax_launch(system, inputs.n, inputs.n_params, options, reads)
    publishes = system.outputs is not None
    node_shape = (capacity, n_dirs * (1 + 2 * system.n_outputs)) if publishes else None
    # No global scratch: the kernel keeps a trajectory's working set in
    # registers or thread-local memory.
    hist, accepted, rejected, loop_steps, hook_out, *published = ensemble_ffi_call(
        launch,
        inputs,
        settings,
        n_save_hist=inputs.n_save if options.save_history else 1,
        hook_size=max(1, hook_size),
        node_shape=node_shape,
    )
    quantities = (
        None if n_out == 0 else hook_out.reshape(inputs.n, n_kept, n_dirs, n_out)
    )
    stats = SolverStats(
        accepted_steps=accepted, rejected_steps=rejected, loop_steps=loop_steps
    )
    raw = hist, quantities, (stats if return_stats else None)
    return (raw, published[0]) if publishes else raw


@functools.cache
def _make_jax_launch(
    system: System,
    n: int,
    n_params: int,
    options: KernelOptions,
    reads: bool,
) -> CudaLaunch | CpuLaunch | HipLaunch:
    """Compile, load and size the kernel behind one ensemble launch."""
    kernel, tpb = make_generated_kernel(system, n_params, options)
    if TARGET == "cpu":
        return CpuLaunch(kernel)
    if TARGET == "hip":
        return HipLaunch(kernel, tpb)
    return make_launch(
        kernel,
        solver_argtypes(reads, system.outputs is not None),
        grid=(n + tpb - 1) // tpb,
        block=(tpb, 1, 1),
    )


def by_forward_mode(
    fn: Callable[..., Any], *, independent_rows: bool = False
) -> Callable[..., Any]:
    """Wrap ``fn`` so that reverse mode differentiates it in ``fn``'s own arguments, by forward sensitivities.

    ``fn`` takes arrays and returns one array: typically a model whose few
    parameters set the inputs of a :func:`modax.solve` (initial states,
    parameter rows) and whose output comes from the solve.

    **What it does.** Forward mode (``jax.jvp``, ``jax.jacfwd``) passes
    through unchanged. Under reverse mode (``jax.grad``, ``jax.vjp``,
    ``jax.jacrev``) the wrapper integrates a forward-sensitivity column per
    element of the arguments that move, hands JAX the product of that
    Jacobian with the tangent, and JAX transposes the product. An argument
    that does not move takes no column.

    **Why it helps.** Without it, reverse mode reaches the solve with
    tangents whose dependence on the parameters JAX does not show it, so
    modax seeds a unit column per raw input of the solve, every initial
    state and every column of the parameter rows, and transposes those.
    That costs a column per raw input where a handful of parameters move,
    and unit columns lie outside the error control: where they are large
    and the physical combination small, their integration error survives
    the cancellation. On DISCO-EB the derivative in ``T_cmb`` came out 12
    percent off ``jax.jacfwd`` at ``rtol=1e-4`` in single precision. The
    wrapper differentiates in the parameters instead, a column for each,
    along a physical direction.

    **independent_rows.** Set it when row ``r`` of the output depends on
    row ``r`` of every argument alone, as in a batch of independent
    problems, with the rows on the first axis of every argument and of the
    output. Each column is then seeded with the same element in every row,
    so one column per element of a row gives every row's derivative, where
    ``jax.jacfwd`` would take a column per element of every row. DISCO-EB's
    ``solve_eb`` uses it, one row per cosmology: a gradient of two
    cosmologies' CMB spectra in four parameters took 0.68 s, against 6.4 s
    through the unit columns, and eight cosmologies, which ran out of
    memory before, 0.92 s.

    **When to use it.** Wrap the function of the parameters whenever a
    gradient, a VJP or ``jax.jacrev`` passes through a solve whose inputs
    come from fewer parameters than the solve has inputs, or whose
    gradient must agree with ``jax.jacfwd``. It changes nothing in forward
    mode. ``jit`` must sit outside the reverse-mode transform:
    ``jax.jit(jax.grad(f))``, not ``jax.grad(jax.jit(f))``.
    """
    from jax.custom_derivatives import SymbolicZero

    from modax._sensitivity import _reverse_mode

    @jax.custom_jvp
    def wrapped(*args):
        return fn(*args)

    @functools.partial(wrapped.defjvp, symbolic_zeros=True)
    def rule(primals, tangents):
        primals = tuple(jnp.asarray(p) for p in primals)
        live = [i for i, t in enumerate(tangents) if not isinstance(t, SymbolicZero)]
        if not live:
            out = fn(*primals)
            return out, jnp.zeros_like(out)

        def along(*moving):
            # fn of the moving arguments, the others held: they take no tangent,
            # not even a zero one, which a solve's t_span refuses
            args = list(primals)
            for i, x in zip(live, moving):
                args[i] = x
            return fn(*args)

        moving = tuple(primals[i] for i in live)
        dmoving = tuple(tangents[i] for i in live)
        if not _reverse_mode(dmoving):
            return jax.jvp(along, moving, dmoving)
        if independent_rows:
            out, tangent = _row_columns(along, moving, dmoving)
        else:
            jacobians, out = jax.jacfwd(
                lambda *a: (lambda v: (v, v))(fn(*a)), tuple(live), has_aux=True
            )(*primals)
            tangent = sum(
                jnp.tensordot(jac, tangents[i], axes=jnp.ndim(tangents[i]))
                for jac, i in zip(jacobians, live)
            )
        # in the output's precision: a tangent may be wider (single precision)
        return out, jnp.asarray(tangent).astype(out.dtype)

    return wrapped


def _row_columns(fn, primals, tangents):
    """``fn``'s output and its tangent, from one forward column per element of a row of each argument.

    Row ``r`` of the output depends on row ``r`` of each argument alone, so a
    column seeded with the same element in every row gives each row's
    derivative in that element at once. The tangent is then the sum, over
    the columns, of each row's derivative times that row's element of the
    tangent: a contraction JAX transposes.
    """
    seeds = []  # (argument, element) of every column
    for i in range(len(primals)):
        width = int(np.prod(primals[i].shape[1:]))
        seeds += [(i, e) for e in range(width)]
    directions = []
    for i, p in enumerate(primals):
        stack = np.zeros((len(seeds),) + p.shape, dtype=p.dtype)
        for s, (j, e) in enumerate(seeds):
            if j == i:
                stack[s].reshape(p.shape[0], -1)[:, e] = 1.0
        directions.append(jnp.asarray(stack))
    out, columns = jax.vmap(lambda *d: jax.jvp(fn, primals, d))(*directions)
    out = out[0]  # the same in every column
    tangent = 0.0
    for s, (i, e) in enumerate(seeds):
        t = jnp.asarray(tangents[i]).reshape(primals[i].shape[0], -1)[:, e]
        tangent = tangent + columns[s] * t.reshape((-1,) + (1,) * (out.ndim - 1))
    return out, tangent


def clear_caches() -> None:
    """Drop the compiled kernels and the derivative helpers this process holds.

    Every problem size and option set compiles a kernel of its own, and the
    caches keep it alive for the life of the process, so call this when
    sweeping problem sizes in one process.
    """
    from modax._blocks import _graph_launch

    for cache in (
        _make_jax_launch,
        _graph_launch,
        _system,
        make_generated_kernel,
        make_graph_kernel,
        one_table_eval_fn,
        table_eval_fn,
        tail_fn,
        state_outputs,
        sparse_direct_solver_for,
        dense_lu_solver,
    ):
        cache.cache_clear()
    clear_sensitivity_caches()
    gc.collect()
