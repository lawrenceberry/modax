"""``modax.solve``: the one entry point, from the arguments to the kernel launch."""

from __future__ import annotations

import functools
import gc
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from modax import _precision, _rodas5P, _tsit5
from modax._generated import Regimes, System, make_generated_kernel
from modax._jax_common import (
    ensemble_ffi_call,
    make_custom_vmap_solver,
    make_directional_solver,
    prepare_inputs,
)
from modax._jax_numba_custom_call import CudaLaunch, make_launch
from modax._methods import Auto, Method, Rodas4PW, Rodas5P, Tsit5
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
from modax._sparsity import Pattern, normalize_sparsity

if TYPE_CHECKING:
    from modax._sparsity import Sparsity


@dataclass(frozen=True)
class Tabulate:
    """Keep quantities of a solve at its own steps, for another solve to read as inputs.

    Args:
        quantities: ``quantities(y, t, p) -> tuple`` of the numbers to keep,
            shaped like the right-hand side and compiled the same way.
        capacity: The most nodes a trajectory's row of the table holds. A
            solve that needs more ends its row in values that are not numbers.
        max_spacing: The most two neighbouring nodes may lie apart, as a
            share of ``|t|``. 0 keeps a node per step and no other. The
            nodes at the solve's own steps lie where its equations change
            quickly, and the spacing gives the readers a floor on how finely
            the rest is resolved. A step longer than the spacing gets nodes
            inside it, their states from the solver's continuous extension:
            such a node costs a call of the quantities, not a step.
    """

    quantities: Callable[..., tuple[float, ...]]
    capacity: int = 4096
    max_spacing: float = 0.0

    def __post_init__(self) -> None:
        if self.capacity < 3:
            raise ValueError("a table holds at least three nodes")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Table:
    """Quantities of a solve at its own steps, as a piecewise cubic in time.

    ``solve(..., tabulate=Tabulate(q))`` returns one, and ``solve(...,
    inputs=table)`` reads one. A node holds a time, the quantities there and
    their time derivatives along the trajectory, which the solve computes
    from the right-hand side by one forward sweep. Between two nodes the
    table is the cubic Hermite interpolant of the two. It is a JAX pytree, and
    its values and slopes carry the derivatives of the solve that made it.

    Attributes:
        nodes: ``(R, capacity, 1 + 2 m)``: per row and node the time, the
            ``m`` values and the ``m`` slopes. The nodes past a row's last
            repeat its last values a long time later, so a reader needs no
            count.
        count: ``(R,)``, the nodes each row holds.
    """

    nodes: jax.Array
    count: jax.Array

    @property
    def n_quantities(self) -> int:
        return (self.nodes.shape[-1] - 1) // 2

    @property
    def times(self) -> jax.Array:
        """The nodes' times, ``(R, capacity)``."""
        return self.nodes[..., 0]

    @property
    def values(self) -> jax.Array:
        """The quantities at the nodes, ``(R, capacity, m)``."""
        return self.nodes[..., 1 : 1 + self.n_quantities]

    @property
    def rates(self) -> jax.Array:
        """Their time derivatives at the nodes, ``(R, capacity, m)``."""
        return self.nodes[..., 1 + self.n_quantities :]

    def __call__(self, t: ArrayLike) -> jax.Array:
        """The quantities at the times ``t``, ``(R, len(t), m)``, by the table's own cubic."""
        t = jnp.atleast_1d(jnp.asarray(t, self.nodes.dtype))
        times, m = self.times, self.n_quantities

        def one(row_times, row_nodes):
            j = jnp.clip(
                jnp.searchsorted(row_times, t, side="right") - 1,
                0,
                row_times.shape[0] - 2,
            )
            a, b = row_nodes[j], row_nodes[j + 1]
            h = (b[:, 0] - a[:, 0])[:, None]
            s = ((t - a[:, 0]) / h[:, 0])[:, None]
            s2, s3 = s * s, s * s * s
            return (
                (1.0 - 3.0 * s2 + 2.0 * s3) * a[:, 1 : 1 + m]
                + h * (s - 2.0 * s2 + s3) * a[:, 1 + m :]
                + (3.0 * s2 - 2.0 * s3) * b[:, 1 : 1 + m]
                + h * (s3 - s2) * b[:, 1 + m :]
            )

        return jax.vmap(one)(times, self.nodes)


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
    sens_error_control: bool = True,
    max_directions_per_thread: int | None = None,
    save_hook: SaveHook | None = None,
    save_history: bool = True,
    trajectories_per_block: int | None = None,
    max_registers: int | None = None,
    cache: bool = False,
    regimes: Regimes | None = None,
    tabulate: Tabulate | None = None,
    inputs: Table | None = None,
    input_rows: ArrayLike | None = None,
) -> SolveOutput | HookedOutput:
    """Integrate an ensemble of ODE trajectories.

    ``method`` picks the stepper: :class:`~modax.Rodas5P` (the default),
    :class:`~modax.Tsit5`, or :class:`~modax.Auto`, which switches between
    them. The method object holds its own numerical options, and the
    arguments here cover the problem and the launch.

    Two solves compose through a :class:`Table`. A system whose right-hand
    side reads functions of time that many of its trajectories share (a
    background that depends on a few of the parameters only) splits into a
    solve of the shared part with ``tabulate``, one trajectory per distinct
    background, and a solve of the rest with ``inputs``, every trajectory of
    which reads its row of the table. The shared part is then integrated
    once, its states leave the other Jacobian, and derivatives pass through
    the table.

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
    spreads them over replicas. Derivatives pass through a table of inputs
    in forward mode. For reverse mode through one, wrap the function that
    makes the table and reads it in :func:`by_forward_mode`.

    Args:
        ode_fn: The right-hand side ``(y, t, p) -> tuple`` of scalars, or
            ``(y, t, p, u)`` with ``inputs``, ``u`` the tuple of their values
            at ``t``. A plain function is ``cuda.jit``-ed for you. See
            Writing ODE callbacks.
        y0: Initial state, ``(n_vars,)`` or ``(N, n_vars)``. Every trajectory
            shares a 1-D state.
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
            Jacobian and ignores it.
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
            at every save time (``(y, t, p, u)`` with ``inputs``), shaped
            like ``ode_fn`` and compiled the same way. The solve returns ``(history, quantities)``, the quantities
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
        regimes: Approximations the trajectories pass through, each holding
            some states still (:class:`Regimes`). With Rodas5P and a
            ``sparsity``.
        tabulate: Keep quantities at the solve's own steps
            (:class:`Tabulate`) and return them as a :class:`Table` after the
            history. With Rodas5P, and without a ``save_hook``.
        inputs: A :class:`Table` whose quantities the right-hand side, the
            hook and the regimes' wish read as ``u``. Its rows must reach
            from the first save time to the last. Differentiable.
        input_rows: ``(N,)`` integers, each trajectory's row of ``inputs``.
            ``None`` reads row ``i`` for trajectory ``i``, or the one row of
            a table that has one.

    Returns:
        The integration history, ``(N, n_save, n_vars)``. With
        ``return_stats``, ``(history, stats)``. With a save hook,
        ``(history, quantities)`` or ``(history, quantities, stats)``. With
        ``tabulate``, the table takes the quantities' place.

    Raises:
        TypeError: If ``method`` is not a Rodas5P, Tsit5 or Auto, or a
            ``save_hook`` does not return a tuple of numbers.
        ValueError: If ``t_span``'s rows disagree with the ensemble,
            ``save_history=False`` comes without a hook,
            ``max_directions_per_thread`` is below 1, or ``tabulate``,
            ``inputs`` and ``regimes`` are combined in a way the kernels do
            not support.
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
    n_params = param_width(params)
    n_inputs = 0 if inputs is None else inputs.n_quantities
    if tabulate is not None:
        if type(method) is not Rodas5P or regimes is not None or inputs is not None:
            raise ValueError("tabulate takes Rodas5P, without regimes or inputs")
        if save_hook is not None:
            raise ValueError(
                "a solve keeps a save_hook's quantities or a table, not both"
            )
    n_hook = n_tabulated = 0
    if tabulate is not None:
        n_tabulated = quantity_count(tabulate.quantities, n_vars, n_params)
    elif save_hook is not None:
        # Typed here, on the host, so a hook of the wrong shape fails before
        # any tracing does.
        n_hook = quantity_count(save_hook, n_vars, n_params, n_inputs)
    # Normalised here because the kernel builders cache on it, and a pattern
    # has to arrive as the same hashable value twice.
    pattern = None if sparsity is None else normalize_sparsity(sparsity, n_vars)
    generated = (
        isinstance(method, (Auto, Rodas4PW))
        or regimes is not None
        or inputs is not None
        or tabulate is not None
    )
    system: OdeFn | System = (
        _system(
            ode_fn,
            n_vars,
            n_inputs,
            pattern,
            regimes,
            save_hook,
            n_hook,
            None if tabulate is None else tabulate.quantities,
            n_tabulated,
        )
        if generated
        else ode_fn
    )
    options = KernelOptions(
        method=method,
        trajectories_per_block=(
            DEFAULT_TRAJECTORIES_PER_BLOCK
            if trajectories_per_block is None
            else int(trajectories_per_block)
        ),
        sparsity=None if isinstance(method, Tsit5) else pattern,
        max_registers=max_registers,
        save_hook=None if generated else save_hook,
        save_history=bool(save_history),
        cache=bool(cache),
        save_steps=0 if tabulate is None else int(tabulate.capacity),
        node_spacing=0.0 if tabulate is None else float(tabulate.max_spacing),
    )
    settings = SolveSettings(rtol, atol, first_step, max_steps, error_weights)
    counted = return_stats or tabulate is not None  # a table needs its node counts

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
        def run_for(n_dirs: int, copies: int = 1):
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
                return_stats=counted,
            )

        return make_directional_solver(
            run_for,
            n_vars,
            n_columns,
            max_directions_per_thread=max_directions_per_thread,
        )

    if inputs is None:
        # placeholders: every solver takes a table, and only a system with inputs reads it
        table = jnp.zeros((1, 1, 1), _precision.jnp_real())
        rows = jnp.zeros((1,), jnp.int32)
    else:
        table = inputs.nodes
        rows = _input_rows(input_rows, int(table.shape[0]))
    leaves = param_leaves(params)
    hist, quantities, stats = make_sensitivity_solver(
        primal_solver,
        directional,
        n_vars,
        [leaf.shape[-1] for leaf in leaves],
    )(y0, t_span, table, rows, *leaves)
    out: tuple[Any, ...] = (hist,)
    if tabulate is not None:
        assert quantities is not None and stats is not None
        out += (_table(quantities[:, :, 0], stats["accepted_steps"]),)
    elif quantities is not None:
        out += (quantities[:, :, 0],)  # the values alone: (N, n_save, n_out)
    if return_stats:
        out += (stats,)
    return cast(Any, out[0] if len(out) == 1 else out)


def _input_rows(input_rows: ArrayLike | None, n_rows: int) -> jax.Array:
    """Each trajectory's row of the table: the caller's, one each in order, or the table's one row."""
    if input_rows is None:
        if n_rows == 1:
            return jnp.zeros((1,), jnp.int32)
        return jnp.arange(n_rows, dtype=jnp.int32)
    rows = np.asarray(input_rows)
    if rows.ndim != 1 or rows.min() < 0 or rows.max() >= n_rows:
        raise ValueError(
            f"input_rows are (N,) rows of a table of {n_rows}, got {rows!r}"
        )
    return jnp.asarray(rows.astype(np.int32))


def _table(nodes: jax.Array, count: jax.Array) -> Table:
    """The table of a tabulating launch's nodes, ``(R, capacity, 1 + 2 m)``, of which a row wrote ``count``.

    The places past a row's last node take its values, with no slope, a
    long time after it: a reader that looks for the piece around a time
    then stops at the last node without counting, and a time a rounding
    error past the end reads the last node's values.
    """
    capacity = nodes.shape[1]
    last = jnp.take_along_axis(nodes, (count - 1)[:, None, None], axis=1)  # (R, 1, w)
    m = (nodes.shape[-1] - 1) // 2
    far = jnp.abs(last[..., :1]) + jnp.abs(nodes[:, :1, :1]) + 1.0
    tail = jnp.concatenate(
        [
            last[..., :1] + 1.0e6 * far,
            last[..., 1 : 1 + m],
            jnp.zeros_like(last[..., 1 + m :]),
        ],
        axis=-1,
    )
    written = (jnp.arange(capacity)[None, :] < count[:, None])[:, :, None]
    return Table(jnp.where(written, nodes, tail), count)


@functools.cache
def _system(
    rhs: OdeFn,
    n: int,
    n_inputs: int,
    pattern: Pattern | None,
    regimes: Regimes | None,
    hook: SaveHook | None,
    n_hook: int,
    tabulated: Any,
    n_tabulated: int,
) -> System:
    """The generated kernel's system, the same object for the same arguments.

    The kernel builder caches on the system, so a fresh one would mean a
    fresh compile on every solve.
    """
    return System(
        rhs, n, n_inputs, pattern, regimes, hook, n_hook, tabulated, n_tabulated
    )


def _run(
    system: OdeFn | System,
    y0: ArrayLike,
    t_span: ArrayLike,
    params: Params,
    table: jax.Array,
    rows: jax.Array,
    *,
    options: KernelOptions,
    settings: SolveSettings,
    return_stats: bool,
) -> RawOutput:
    """Launch the kernel once and return its :data:`~modax._sensitivity.RawOutput`.

    The quantities are ``(N, n_save, 1 + n_sens, n_out)``, each save's values
    and then their tangents along the spec's directions, or ``None`` without
    a hook. A tabulating launch has a row per node in place of the saves.
    ``table`` and ``rows`` are the inputs of a system that reads some, and
    placeholders otherwise.
    """
    reads = isinstance(system, System) and system.n_inputs > 0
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
    n_out, n_kept = 0, inputs.n_save
    hook_size = 0
    if isinstance(system, System):
        # The generated kernel builds its own hook from the system's quantities and reads the
        # rows' extent from the array, so one kernel serves any number of saves.
        n_out = system.n_hook
        if system.tabulated is not None:
            # a node per step, of a time and two numbers a quantity
            n_out, n_kept = 1 + 2 * system.n_tabulated, options.save_steps
        hook_size = n_out * n_dirs * n_kept
        width = n_dirs * (1 + 2 * system.n_inputs)
        if inputs.table is not None and inputs.table.shape[-1] != width:
            raise ValueError("the table of inputs does not hold a column per direction")
    elif options.save_hook is not None:
        # The user's quantities become the kernel's hook here, where the spec
        # and the save count are known: values and tangents, save after save.
        n_params = own_params(inputs.n_params, spec)
        n_out = quantity_count(options.save_hook, inputs.n_vars, n_params)
        options = replace(
            options,
            save_hook=quantity_hook(
                options.save_hook, n_out, inputs.n_vars, n_params, spec
            ),
            hook_size=n_out * n_dirs * n_kept,
        )
        hook_size = options.hook_size
    launch = _make_jax_launch(
        system, inputs.n, inputs.n_vars, inputs.n_params, options, reads
    )
    # No global scratch: every kernel keeps a trajectory's working set in
    # registers, thread-local or shared memory.
    hist, accepted, rejected, loop_steps, hook_out = ensemble_ffi_call(
        launch,
        inputs,
        settings,
        n_save_hist=inputs.n_save if options.save_history else 1,
        hook_size=max(1, hook_size),
    )
    quantities = (
        None if n_out == 0 else hook_out.reshape(inputs.n, n_kept, n_dirs, n_out)
    )
    stats = SolverStats(
        accepted_steps=accepted, rejected_steps=rejected, loop_steps=loop_steps
    )
    return hist, quantities, (stats if return_stats else None)


@functools.cache
def _make_jax_launch(
    system: OdeFn | System,
    n: int,
    n_vars: int,
    n_params: int,
    options: KernelOptions,
    reads: bool,
) -> CudaLaunch:
    """Compile, load and size the kernel behind one ensemble launch."""
    if isinstance(system, System):
        kernel, tpb = make_generated_kernel(system, n_params, options)
    elif isinstance(options.method, Tsit5):
        kernel, tpb = _tsit5.make_kernel(system, n, n_vars, options)
    else:
        kernel, tpb = _rodas5P.make_kernel(system, n_vars, n_params, options)
    return make_launch(
        kernel, solver_argtypes(reads), grid=(n + tpb - 1) // tpb, block=(tpb, 1, 1)
    )


def by_forward_mode(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``fn`` so that reverse mode differentiates it through its forward-mode Jacobian.

    ``fn`` takes arrays and returns one array. Under ``jax.grad``,
    ``jax.vjp`` and the rest the wrapper takes ``jax.jacfwd`` of ``fn``, a
    column per element of its arguments, and hands JAX the product of that
    Jacobian with the tangent, which JAX transposes. It is for a function
    that chains two solves through a :class:`Table`: no rule can transpose
    the second solve in the table's nodes, but the chain has few parameters.
    Forward mode passes through unchanged, and ``jit`` must sit outside the
    reverse-mode transform.
    """
    from modax._sensitivity import _reverse_mode

    @jax.custom_jvp
    def wrapped(*args):
        return fn(*args)

    @wrapped.defjvp
    def rule(primals, tangents):
        if not _reverse_mode(tangents):
            return jax.jvp(fn, primals, tangents)
        argnums = tuple(range(len(primals)))
        jacobians, out = jax.jacfwd(
            lambda *a: (lambda v: (v, v))(fn(*a)), argnums, has_aux=True
        )(*primals)
        tangent = sum(
            jnp.tensordot(jac, t, axes=jnp.ndim(t))
            for jac, t in zip(jacobians, tangents)
        )
        return out, tangent

    return wrapped


def clear_caches() -> None:
    """Drop the compiled kernels and the derivative helpers this process holds.

    Every problem size and option set compiles a kernel of its own, and the
    caches keep it alive for the life of the process, so call this when
    sweeping problem sizes in one process.
    """
    _make_jax_launch.cache_clear()
    _system.cache_clear()
    _tsit5._make_kernel.cache_clear()
    _rodas5P.make_kernel.cache_clear()
    make_generated_kernel.cache_clear()
    clear_sensitivity_caches()
    gc.collect()
