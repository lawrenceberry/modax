"""``modax.solve``: the one entry point, from the arguments to the kernel launch."""

from __future__ import annotations

import functools
import gc
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numba_cuda_mlir import types as numba_types

from modax import _rodas5P, _tsit5
from modax._hierarchy import Block, Hierarchy, as_hierarchy, make_hierarchy_kernel
from modax._jax_common import (
    ensemble_ffi_call,
    make_custom_vmap_solver,
    make_directional_solver,
    normalize_y0_params,
    prepare_inputs,
)
from modax._jax_numba_custom_call import CudaLaunch, make_launch
from modax._methods import Auto, Method, Rodas5P, Tsit5
from modax._numba_common import (
    SOLVER_ARGTYPES,
    HookedOutput,
    OdeFn,
    SaveHook,
    SolveOutput,
    SolverStats,
    SolveSettings,
)
from modax._options import DEFAULT_TRAJECTORIES_PER_BLOCK, KernelOptions, Tabulated
from modax._params import Params, as_param_row, param_leaves, param_width
from modax._sensitivity import (
    DirectionalSolver,
    RawOutput,
    SensitivitySpec,
    make_sensitivity_solver,
    own_params,
    quantity_count,
    quantity_hook,
)
from modax._sensitivity import clear_caches as clear_sensitivity_caches
from modax._sparsity import Pattern, normalize_sparsity, pattern_mask
from modax._split import SplitHierarchy, make_split_kernel

if TYPE_CHECKING:
    from modax._sparsity import Sparsity

System = OdeFn | Hierarchy | SplitHierarchy
"""What a kernel integrates: a plain right-hand side, a hierarchy or a split system."""


def solve(
    ode_fn: OdeFn | Block | Hierarchy,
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
    sens_error_control: bool = True,
    max_directions_per_thread: int | None = None,
    save_hook: SaveHook | None = None,
    save_history: bool = True,
    trajectories_per_block: int | None = None,
    max_registers: int | None = None,
    cache: bool = False,
    shared: SharedBlock | None = None,
) -> SolveOutput | HookedOutput:
    """Integrate an ensemble of ODE trajectories.

    ``ode_fn`` is a plain right-hand side, a :class:`~modax.Block`, a
    :class:`~modax.Hierarchy`, or a system split by
    :meth:`Hierarchy.from_sparsity <modax.Hierarchy.from_sparsity>`.
    ``method`` picks the stepper: :class:`~modax.Rodas5P` (the default),
    :class:`~modax.Tsit5`, or :class:`~modax.Auto`, which switches between
    them. The method object holds its own numerical options, and the
    arguments here cover the problem and the launch. In a hierarchy,
    ``method`` steps every block that names no method of its own.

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
    spreads them over replicas. That works for Tsit5 and Rodas5P on plain systems
    and for Rodas5P blocks in a hierarchy.

    Args:
        ode_fn: The right-hand side ``(y, t, p) -> tuple`` of scalars, a
            :class:`~modax.Block`, a :class:`~modax.Hierarchy`, or the result
            of :meth:`Hierarchy.from_sparsity
            <modax.Hierarchy.from_sparsity>`. A plain function is
            ``cuda.jit``-ed for you. See Writing ODE callbacks.
        y0: Initial state, ``(n_vars,)`` or ``(N, n_vars)``. Every trajectory
            shares a 1-D state. For a hierarchy, the blocks' states upstream
            first (or in its ``layout``'s order).
        t_span: Save times, ``(n_save,)`` shared by the ensemble or
            ``(N, n_save)`` with one increasing row per trajectory. A row's
            first entry is where that trajectory starts and its last where it
            stops, so trajectories can start and end at times of their own.
            Not differentiable.
        params: Parameters: an array, ``(n_params,)`` or ``(N, n_params)``,
            or a pytree of them (a tuple, a dict) whose leaves are ``()``,
            ``(k,)`` or ``(N, k)`` and concatenate, in ``jax.tree.leaves``
            order, into the row ``ode_fn`` sees. ``N`` comes
            from whichever of ``y0``, ``params`` and ``t_span`` has a batch
            axis. Batched ones must agree.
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
            control.
        return_stats: Also return a dict of per-trajectory step counters,
            ``accepted_steps``, ``rejected_steps`` and ``loop_steps``, each
            ``(N,)``.
        sparsity: The Jacobian's pattern: an ``(n_vars, n_vars)`` mask, a
            scipy sparse matrix, or an ``(nnz, 2)`` array of ``(row, col)``
            pairs. It must cover every structural nonzero. Rodas5P colours the
            Jacobian's columns (one AD sweep per colour, not per column) and
            compiles a sparse direct LU for the pattern. Tsit5 forms no
            Jacobian and ignores it. A hierarchy's blocks carry their own.
        sens_error_control: Hold the sensitivities to the tolerance too, when
            differentiated. ``False`` takes them out of step-size control, so
            the joint solve takes the plain solve's steps.
        max_directions_per_thread: The most directions one thread
            integrates when the solve is differentiated. ``None`` puts every
            direction in its trajectory's thread. An integer splits the
            directions into groups of at most that many, each in a thread of
            its own beside a copy of the trajectory, so a small ensemble's
            directions run side by side. Every copy repeats the primal.
        save_hook: A function ``(y, t, p) -> tuple`` of quantities to keep
            at every save time, shaped like ``ode_fn`` and compiled the same
            way. The solve returns ``(history, quantities)``, the quantities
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
        shared: A block of the hierarchy that groups of trajectories have in
            common (:class:`SharedBlock`). It integrates once per group, in a
            launch of its own beside this one, and every trajectory reads the
            result. A solve with one has one save grid for the ensemble and
            is not differentiable.

    Returns:
        The integration history, ``(N, n_save, n_vars)``. With
        ``return_stats``, ``(history, stats)``. With a save hook,
        ``(history, quantities)`` or ``(history, quantities, stats)``.

    Raises:
        TypeError: If ``method`` is not a Rodas5P, Tsit5 or Auto, or a
            ``save_hook`` does not return a tuple of numbers.
        ValueError: If ``t_span``'s rows disagree with the ensemble, a
            hierarchy or split system gets a ``sparsity`` or a ``y0`` of the
            wrong width, ``save_history=False`` comes without a hook, or
            ``max_directions_per_thread`` is below 1.
    """
    method = Rodas5P() if method is None else method
    if not isinstance(method, (Rodas5P, Tsit5, Auto)):
        raise TypeError(f"method must be Rodas5P, Tsit5 or Auto, got {method!r}")
    if max_directions_per_thread is not None and max_directions_per_thread < 1:
        raise ValueError(
            "max_directions_per_thread must be at least 1, got "
            f"{max_directions_per_thread}"
        )
    if save_hook is None and not save_history:
        raise ValueError("save_history=False needs a save_hook to consume the saves")
    n_vars = int(jnp.shape(y0)[-1])
    system, pattern, max_driver = _system(ode_fn, method, n_vars, sparsity)
    n_params = param_width(params)
    if save_hook is not None:
        # Typed here, on the host, so a hook of the wrong shape fails before
        # any tracing does.
        quantity_count(save_hook, n_vars, n_params)
    options = KernelOptions(
        method=method,
        trajectories_per_block=(
            DEFAULT_TRAJECTORIES_PER_BLOCK
            if trajectories_per_block is None
            else int(trajectories_per_block)
        ),
        sparsity=pattern,
        max_registers=max_registers,
        save_hook=save_hook,
        save_history=bool(save_history),
        split_max_driver=max_driver,
        cache=bool(cache),
    )
    settings = SolveSettings(rtol, atol, first_step, max_steps, error_weights)
    if shared is not None:
        if not isinstance(system, Hierarchy) or isinstance(system, SplitHierarchy):
            raise ValueError("shared names a block of a Hierarchy")
        tabulated, group_column, filling = _solve_shared(
            system, shared, y0, t_span, params, method, settings
        )
        options = replace(options, tabulated=tabulated)

    # The JVP rule wraps the vmap-aware solvers rather than the other way
    # round: custom_vmap's own JVP path instantiates symbolic zeros, which is
    # what tells the rule which inputs move.
    primal_solver = make_custom_vmap_solver(
        functools.partial(
            _run,
            system,
            options=options,
            settings=settings,
            return_stats=return_stats,
            table=filling if shared is not None else None,
        )
    )

    def directional(n_columns: int) -> DirectionalSolver:
        # The kernel integrates a column per direction, seeded with that
        # direction's window of the parameter row.
        def run_for(n_dirs: int, copies: int = 1):
            if shared is not None:
                raise NotImplementedError(
                    "a solve with a shared block is not differentiable"
                )
            # ``copies`` repeats every trajectory, and so its error weights.
            weights = settings.error_weights
            if copies > 1 and weights is not None and np.ndim(weights) == 2:
                weights = np.repeat(np.asarray(weights), copies, axis=0)
            return functools.partial(
                _run,
                system,
                options=replace(
                    options,
                    spec=SensitivitySpec(
                        n_vars, n_params, n_dirs, error_control=sens_error_control
                    ),
                ),
                settings=replace(settings, error_weights=weights),
                return_stats=return_stats,
            )

        return make_directional_solver(
            run_for,
            n_vars,
            n_columns,
            max_directions_per_thread=max_directions_per_thread,
        )

    leaves = param_leaves(params)
    if shared is not None:
        # a trajectory's group, its row of the block's table, rides behind its own parameters
        n = group_column.shape[0]
        leaves = [
            jnp.concatenate(
                [
                    jnp.broadcast_to(jnp.atleast_2d(leaf), (n, leaf.shape[-1]))
                    for leaf in leaves
                ]
                + [group_column],
                axis=1,
            )
        ]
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
    return cast(Any, out[0] if len(out) == 1 else out)


@dataclass(frozen=True, eq=False)
class SharedBlock:
    """A hierarchy block that groups of trajectories share, to integrate once per group.

    A block that reads no other block and whose parameters and initial state
    are the same across a group has the same trajectory in every member.
    :func:`solve` integrates it for one member of each group, in a launch of
    its own on a second CUDA stream, beside the hierarchy's launch. That
    launch writes a node after every step it accepts: the time, the state,
    its rates and their time derivative, and the block's published quantities
    with two time derivatives. A trajectory of the hierarchy steps no shared
    block. Where its own step ends it reads the quintic through the two nodes
    around that time, waiting for them if the other launch has not come that
    far, and it does no work of its own at a node.

    The nodes are the block's own steps, so they lie where its equations
    change quickly, whatever the model. Nothing of the hierarchy steers them:
    ``max_relative_step`` and ``tolerance_scale`` are the handles on how
    finely the block is resolved for its readers. Results do not depend on
    how the two launches interleave.

    A solve with a shared block has one save grid for the ensemble and is not
    differentiable.

    Args:
        block: The shared block, one of the hierarchy's that reads nothing
            and publishes quantities through ``outputs``.
        group: ``(N,)`` integers, static: trajectories with the same value
            share the block's parameters and initial state.
        capacity: The most nodes a group's row of the table holds. A solve
            that needs more ends in values that are not numbers.
        max_relative_step: A cap on a step of the block's solve, as a share
            of ``|t|``. 0 leaves its steps to its error control alone.
        tolerance_scale: A factor on the tolerances of the block's solve.
    """

    block: Block
    group: Any
    capacity: int = 8192
    max_relative_step: float = 0.0
    tolerance_scale: float = 1.0


@functools.cache
def _node_hook(block: Block, n_params: int):
    """A save hook giving a node of ``block`` as the hierarchy's kernel reads it.

    The time, the state, its rates ``g``, their time derivative ``D f[(g,
    1)]``, and the published quantities with their first and second time
    derivatives, as the hierarchy kernel's own node work computes them after
    a step of a block it integrates itself.
    """
    from numba_cuda_mlir import cuda

    from modax._codegen import compile_device_source
    from modax._numba_common import as_cuda_device
    from modax._sensitivity import (
        make_quantity_second_tangent,
        make_quantity_tangent,
        make_tangent,
    )

    n, m = int(block.n), int(block.n_outputs or 0)
    rhs, outputs = as_cuda_device(block.rhs), as_cuda_device(block.outputs)
    names = (
        ["t"]
        + [f"y[{j}]" for j in range(n)]
        + [f"g[{j}]" for j in range(n)]
        + [f"s2[{j}]" for j in range(n)]
        + [f"q[{j}]" for j in range(m)]
        + [f"q1[{j}]" for j in range(m)]
        + [f"q2[{j}]" for j in range(m)]
    )
    lines = [
        "def node_data(y_in, t, p_in):",
        f"    y = cuda.local.array({n}, real)",
        f"    p = cuda.local.array({n_params}, real)",
        f"    zero = cuda.local.array({n_params}, real)",
        f"    g = cuda.local.array({n}, real)",
        f"    s2 = cuda.local.array({n}, real)",
        f"    q = cuda.local.array({m}, real)",
        f"    q1 = cuda.local.array({m}, real)",
        f"    q2 = cuda.local.array({m}, real)",
        f"    for j in range({n}):",
        "        y[j] = y_in[j]",
        f"    for c in range({n_params}):",
        "        p[c] = p_in[c]",
        "        zero[c] = 0.0",
        "    rates = rhs(y, t, p)",
        f"    for j in range({n}):",
        "        g[j] = rates[j]",
        "    tangent(s2, y, t, p, g, 1.0, zero)",
        "    values = outputs(y, t, p)",
        f"    for j in range({m}):",
        "        q[j] = values[j]",
        "    out_tangent(q1, y, t, p, g, 1.0, zero)",
        "    out_second(q2, y, t, p, g, 1.0, zero, g, 1.0, zero, s2, 0.0, zero)",
        "    return (" + ", ".join(names) + ",)",
    ]
    namespace = dict(
        cuda=cuda,
        real=numba_types.float32,
        rhs=rhs,
        outputs=outputs,
        tangent=make_tangent(rhs, n, n_params),
        out_tangent=make_quantity_tangent(outputs, m, n, n_params),
        out_second=make_quantity_second_tangent(outputs, m, n, n_params),
    )
    return compile_device_source("node_data", lines, namespace)


def _solve_shared(
    hierarchy: Hierarchy,
    shared: SharedBlock,
    y0,
    t_span,
    params,
    method,
    settings: SolveSettings,
):
    """Launch the shared block's solve: its place in the kernel, every trajectory's group column, and the table.

    The table comes as ``(rows, held, counts)``: the launch's raw hook rows,
    which no operation may touch before the hierarchy's kernel has read them
    (anything queued on the caller's stream would run while the side stream
    still writes them), the buffers that launch still reads and writes, and
    its count of nodes per group.
    """
    if shared.block not in hierarchy.blocks:
        raise ValueError("the shared block is not one of the hierarchy's")
    b = hierarchy.blocks.index(shared.block)
    block, offset = shared.block, hierarchy.offsets[b]
    if block.reads:
        raise ValueError("a shared block reads no other block")
    if block.outputs is None:
        raise NotImplementedError(
            "a shared block publishes through an outputs function"
        )
    span = jnp.asarray(t_span)
    if span.ndim != 1:
        raise ValueError(
            "a solve with a shared block has one save grid for the ensemble"
        )
    group = np.asarray(shared.group)
    _, leaders, inverse = np.unique(group, return_index=True, return_inverse=True)
    y0_all, params_all, n, _ = normalize_y0_params(y0, as_param_row(params))
    if group.shape != (n,):
        raise ValueError(
            f"group has shape {group.shape}, the ensemble {n} trajectories"
        )
    weights = settings.error_weights
    if weights is not None:
        weights = np.asarray(weights)[..., offset : offset + block.n]
        weights = weights[leaders] if weights.ndim == 2 else weights
    scale = float(shared.tolerance_scale)
    held: list = []
    _run(
        block.rhs,
        y0_all[leaders, offset : offset + block.n],
        jnp.stack([span[0], span[-1]]),
        params_all[leaders],
        options=KernelOptions(
            method=block.method or method,
            side_stream=True,
            save_hook=_node_hook(block, int(params_all.shape[1])),
            save_history=False,
            save_steps=int(shared.capacity),
            max_relative_step=float(shared.max_relative_step),
        ),
        settings=replace(
            settings,
            error_weights=weights,
            rtol=settings.rtol * scale,
            atol=settings.atol * scale,
        ),
        return_stats=False,
        held=held,
    )
    tabulated = Tabulated(b, block.n, int(block.n_outputs or 0))
    column = jnp.asarray(inverse.astype(np.float32))[:, None]
    # held ends with (accepted, rejected, loop, hist, hook rows): the rows are the table, and the
    # accepted counter is the count of nodes written
    return tabulated, column.astype(params_all.dtype), (held[-1], held, held[-5])


def _system(
    ode_fn: OdeFn | Block | Hierarchy | SplitHierarchy,
    method: Method,
    n_vars: int,
    sparsity: Sparsity | None,
) -> tuple[System, Pattern | None, int]:
    """What the kernel integrates, the Jacobian pattern it gets, and the split's driver bound.

    The method picks the kernel of a plain system, and nothing else does:
    Rodas5P and Tsit5 have kernels of their own, and ``Auto`` runs as a
    one-block hierarchy.
    """
    if isinstance(ode_fn, SplitHierarchy):
        if sparsity is not None:
            raise ValueError("a split system carries its own pattern; pass none")
        if ode_fn.n != n_vars:
            raise ValueError(f"the split system has {ode_fn.n} states, y0 {n_vars}")
        return ode_fn, ode_fn.sparsity, ode_fn.max_driver
    hierarchy = as_hierarchy(ode_fn)
    if hierarchy is not None:
        if hierarchy.n_vars != n_vars:
            raise ValueError(
                f"the hierarchy has {hierarchy.n_vars} states, y0 has {n_vars}"
            )
        if sparsity is not None:
            raise ValueError(
                "a hierarchy's blocks carry their own sparsity; pass none to solve"
            )
        return hierarchy, None, 16
    rhs = cast(OdeFn, ode_fn)
    if isinstance(method, Tsit5):
        return rhs, None, 16
    # Normalised here because the kernel builders cache on it, and a pattern
    # has to arrive as the same hashable value twice.
    pattern = None if sparsity is None else normalize_sparsity(sparsity, n_vars)
    if isinstance(method, Auto):
        return (
            cast(Hierarchy, as_hierarchy(_one_block(rhs, n_vars, pattern, method))),
            None,
            16,
        )
    return rhs, pattern, 16


@functools.cache
def _one_block(rhs: OdeFn, n: int, pattern: Pattern | None, method: Method) -> Block:
    """Wrap a plain system as a one-block hierarchy, the same object every call.

    The hierarchy kernel caches on the block, so a fresh block would mean a
    fresh compile on every solve.
    """
    sparsity = None if pattern is None else pattern_mask(pattern)
    return Block(rhs, n, sparsity=sparsity, method=method)


def _run(
    system: System,
    y0: ArrayLike,
    t_span: ArrayLike,
    params: Params,
    *,
    options: KernelOptions,
    settings: SolveSettings,
    return_stats: bool,
    table: Any = None,
    held: list | None = None,
) -> RawOutput:
    """Launch the kernel once and return its :data:`~modax._sensitivity.RawOutput`.

    The quantities are ``(N, n_save, 1 + n_sens, n_out)``, each save's values
    and then their tangents along the spec's directions, or ``None`` without
    a hook.
    """
    inputs = prepare_inputs(y0, t_span, params, settings, options.spec)
    if options.tabulated is not None:
        filling, inputs_of_it, counts = table
        inputs = replace(
            inputs,
            table_columns=options.tabulated.columns,
            table=filling,
            table_counts=counts,
            held=tuple(inputs_of_it),
        )
    if held is not None:
        held.extend(inputs.arrays)
    spec = options.spec
    n_out = n_dirs = 0
    if options.save_hook is not None:
        # The user's quantities become the kernel's hook here, where the spec
        # and the save count are known: values and tangents, save after save.
        n_params = own_params(inputs.n_params, spec)
        n_out = quantity_count(options.save_hook, inputs.n_vars, n_params)
        n_dirs = 1 + (spec.n_sens if spec is not None else 0)
        options = replace(
            options,
            save_hook=quantity_hook(
                options.save_hook, n_out, inputs.n_vars, n_params, spec
            ),
            hook_size=n_out * n_dirs * (options.save_steps or inputs.n_save),
        )
    launch = _make_jax_launch(system, inputs.n, inputs.n_vars, inputs.n_params, options)
    # No global scratch: every kernel keeps a trajectory's working set in
    # registers, thread-local or shared memory.
    hist, accepted, rejected, loop_steps, hook_out = ensemble_ffi_call(
        launch,
        inputs,
        settings,
        n_save_hist=inputs.n_save if options.save_history else 1,
        hook_size=max(1, options.hook_size),
    )
    if held is not None:
        # its outputs too: nothing else may be given their buffers while the kernel writes them
        held.extend((accepted, rejected, loop_steps, hist, hook_out))
    quantities = (
        None
        if n_out == 0 or options.save_steps  # step nodes are read from the raw rows
        else hook_out.reshape(inputs.n, inputs.n_save, n_dirs, n_out)
    )
    stats = SolverStats(
        accepted_steps=accepted, rejected_steps=rejected, loop_steps=loop_steps
    )
    return hist, quantities, (stats if return_stats else None)


@functools.cache
def _make_jax_launch(
    system: System, n: int, n_vars: int, n_params: int, options: KernelOptions
) -> CudaLaunch:
    """Compile, load and size the kernel behind one ensemble launch."""
    if isinstance(system, SplitHierarchy):
        kernel, tpb = make_split_kernel(
            system.ode_fn, n_vars, n_params, options, system.split
        )
    elif isinstance(system, Hierarchy):
        kernel, tpb = make_hierarchy_kernel(system, n_params, options)
    elif isinstance(options.method, Tsit5):
        kernel, tpb = _tsit5.make_kernel(system, n, n_vars, options)
    else:
        kernel, tpb = _rodas5P.make_kernel(system, n_vars, n_params, options)
    argtypes = SOLVER_ARGTYPES
    if options.tabulated is not None:
        # the table another launch is writing and its counts of nodes, after the weights
        argtypes = (
            argtypes[:9]
            + (numba_types.float32[:, ::1], numba_types.int32[::1])
            + argtypes[9:]
        )
    return make_launch(
        kernel,
        argtypes,
        side=options.side_stream,
        # the counter of nodes a side launch counts in through atomics starts at zero
        zero_ret=1 if options.save_steps else -1,
        grid=(n + tpb - 1) // tpb,
        block=(tpb, 1, 1),
    )


def clear_caches() -> None:
    """Drop the compiled kernels and the derivative helpers this process holds.

    Every problem size and option set compiles a kernel of its own, and the
    caches keep it alive for the life of the process, so call this when
    sweeping problem sizes in one process.
    """
    _make_jax_launch.cache_clear()
    _one_block.cache_clear()
    _tsit5._make_kernel.cache_clear()
    _rodas5P.make_kernel.cache_clear()
    make_hierarchy_kernel.cache_clear()
    make_split_kernel.cache_clear()
    clear_sensitivity_caches()
    gc.collect()
