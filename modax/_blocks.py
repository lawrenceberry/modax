"""``modax.Block``: several systems in one solve, each reading the blocks it names.

``solve([a, b, ...], (y0_a, y0_b, ...), t_span, params)`` integrates a graph
of blocks. A block that names others in :attr:`Block.reads` takes their
outputs at ``t`` as its callbacks' fourth argument, ``u``, the outputs of the
first block it reads and then the next's. A block's outputs are what
:func:`modax.solve` would return for it: its save hook's quantities, or its
state without one. Every block with readers publishes them at its start and
after every step it accepts, with their exact slopes (one forward sweep along
the rates), and its readers see the cubic Hermite polynomial through two
nodes. So an upstream's own steps set its readers' accuracy, and no grid of
samples has to be chosen.

All the blocks run in one launch. Each block's lanes take the CUDA blocks
after those of the blocks it reads, and a reader waits for the nodes its
next step needs, so readers integrate while their upstreams still run.

The blocks share ``params`` and read it as the same row. A block's ensemble
is the batch shape of its ``y0`` (and ``t_span``) broadcast with those of the
blocks it reads; a block nothing reads takes every parameter's too. A
parameter that would widen a block's ensemble varies across trajectories it
does not have, and is not a number in its row. Each leaf is one input of the
solve, so a derivative moves a shared parameter once: forward mode carries
the tangent through every block, and reverse mode launches a unit direction
per moving input of the solve, through all of them, and transposes the
resulting Jacobian.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

from modax import _precision
from modax._jax_common import (
    REVERSE_OVER_DERIVATIVE,
    _batched_like,
    _one_outer,
    fold_directions,
    fold_pairs,
    second_order_pairs,
    second_order_width,
    split_second_order,
    unfold_outer,
    unfold_tangents,
)
from modax._methods import Auto, Method, Rodas5P, Tsit5
from modax._numba_common import OdeFn, SaveHook, SolveSettings
from modax._options import DEFAULT_TRAJECTORIES_PER_BLOCK, KernelOptions
from modax._params import Params, param_leaves
from modax._sensitivity import (
    SensErrorControl,
    SensitivitySpec,
    _reverse_mode,
    _zero_tangent,
    check_error_control,
    quantity_count,
)
from modax._sparsity import normalize_sparsity
from modax._target import TARGET, types

if TYPE_CHECKING:
    from modax._sparsity import Sparsity


@dataclass(frozen=True, eq=False)
class Block:
    """One system of a :func:`modax.solve` over several, with its own options.

    Args:
        rhs: The right-hand side, ``(y, t, p) -> tuple``, or ``(y, t, p, u)``
            for a block that reads others, ``u`` the tuple of their outputs
            at ``t``, the first block's and then the next's.
        reads: The blocks whose outputs this one reads, a block or a
            sequence of them, each in the same solve. A block's outputs are
            its save hook's quantities, or its state without a hook.
        method: :class:`~modax.Rodas5P` (``None``), :class:`~modax.Tsit5` or
            :class:`~modax.Auto`.
        sparsity: The block's Jacobian pattern, as :func:`modax.solve` takes it.
        save_hook: Quantities to keep at the save times, as
            :func:`modax.solve` takes them, ``(y, t, p, u)`` in a block that
            reads others. They are also what the block's readers read.
        save_history: ``False`` keeps the final state alone.
        max_nodes: The most nodes a trajectory of the block publishes for
            its readers: its start, its accepted steps and its ``node_times``.
            A trajectory that runs out stops, and its readers with it, their
            remaining saves not numbers.
        node_times: Times, increasing and known when the solve is traced,
            at which the block also publishes nodes inside its steps, from
            its continuous extension: values and slopes, with no right-hand
            side to evaluate. A reader then
            sees the outputs at least this densely, wherever the block's own
            steps are longer. ``None`` publishes at the steps alone.
        save_ends: Save at the first and last of the solve's times alone,
            for a block whose readers take all they need from its nodes:
            its history and hook values are then at those two times.
        save_states: The states ``save_hook`` reads, when it reads only
            some. A Rodas5P block with ``save_history=False`` and no
            sensitivities then evaluates only these at a save, and the hook
            sees NaN in the others. ``None`` evaluates every state.
        sens_error_control: The solve's ``sens_error_control`` for this block.
            ``None`` takes the solve's.
    """

    rhs: OdeFn
    reads: Block | Sequence[Block] = ()
    method: Method | None = None
    sparsity: Sparsity | None = None
    save_hook: SaveHook | None = None
    save_history: bool = True
    max_nodes: int = 2048
    node_times: ArrayLike | None = None
    save_ends: bool = False
    save_states: Sequence[int] | None = None
    sens_error_control: SensErrorControl | None = None

    @property
    def upstreams(self) -> tuple[Block, ...]:
        """The blocks this one reads, in the order ``u`` holds their outputs."""
        return (self.reads,) if isinstance(self.reads, Block) else tuple(self.reads)


# --- shapes ------------------------------------------------------------------------------


def _lead(a: Any) -> tuple[int, ...]:
    return tuple(jnp.shape(a)[:-1])


def _trimmed(shape: Sequence[int]) -> tuple[int, ...]:
    """``shape`` without its leading ones, which broadcasting adds freely."""
    shape = tuple(shape)
    while shape and shape[0] == 1:
        shape = shape[1:]
    return shape


def _flat(a: jax.Array, batch: tuple[int, ...]) -> jax.Array:
    """``a``, ``(*lead, k)``, broadcast to ``batch`` and flattened to ``(N, k)``.

    ``lead`` may have more leading ones than ``batch`` has axes: a block's
    batch leaves out a parameter's axes that only its readers vary over, and
    with one reader those are ones (:func:`_trimmed` counts them equal).
    """
    n = int(np.prod(batch))
    extra = jnp.ndim(a) - 1 - len(batch)
    if extra > 0 and all(d == 1 for d in jnp.shape(a)[:extra]):
        a = jnp.reshape(a, jnp.shape(a)[extra:])
    return jnp.broadcast_to(a, batch + a.shape[-1:]).reshape((n,) + a.shape[-1:])


def _row(leaves: Sequence[jax.Array], batch, foreign=()) -> jax.Array:
    """The parameter row of every trajectory of ``batch``, ``(N, n_params)``.

    A ``foreign`` leaf varies across trajectories the batch does not have,
    and is not a number in the row.
    """
    n = int(np.prod(batch))
    return jnp.concatenate(
        [
            jnp.full((n, leaf.shape[-1]), jnp.nan, leaf.dtype)
            if i in foreign
            else _flat(leaf, batch)
            for i, leaf in enumerate(leaves)
        ],
        axis=-1,
    )


def _rows_of(a, batched: bool, copies: int, n: int, core: int) -> jax.Array:
    """``a`` as ``copies`` ensembles of ``n`` rows, ``(copies * n, *core)``, row ``b * n + i``.

    ``a`` is shared, ``core`` dimensions, or one row per trajectory, ``(n,
    *core)``, with the mapped axis in front when ``batched``. A shared and
    unmapped ``a`` stays shared.
    """
    a = jnp.asarray(a)
    per_row = a.ndim - int(batched) > core
    if batched and per_row:
        return a.reshape((copies * n,) + a.shape[2:])
    if batched:
        return jnp.repeat(a, n, axis=0)
    if per_row:
        return jnp.tile(a, (copies,) + (1,) * (a.ndim - 1))
    return a


# --- the graph -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Node:
    """One block of the graph, as the launch sees it."""

    system: Any
    options: KernelOptions
    settings: SolveSettings
    batch: tuple[int, ...]
    n_vars: int
    foreign: tuple[int, ...]  # the parameter leaves its ensemble cannot hold
    links: tuple[tuple[int, np.ndarray], ...]  # (upstream, its row per trajectory)
    # every ancestor's row per trajectory, the node's own included
    lineage: dict[int, np.ndarray] = field(default_factory=dict)
    node_times: np.ndarray | None = None  # where it publishes inside its steps
    error_control: SensErrorControl = True  # its joint solve's steps
    save_ends: bool = False  # it saves at the solve's first and last times alone

    @property
    def n(self) -> int:
        return int(np.prod(self.batch))

    @property
    def publishes(self) -> bool:
        return self.system.outputs is not None

    @property
    def reads(self) -> bool:
        return bool(self.links)


@dataclass(frozen=True, eq=False)
class _Graph:
    """Everything static about one solve of blocks, its nodes upstream first."""

    nodes: tuple[_Node, ...]
    widths: tuple[int, ...]  # every parameter leaf's columns
    capacity: int
    return_stats: bool
    max_directions_per_thread: int | None

    @property
    def row_width(self) -> int:
        return sum(self.widths)

    def offset(self, i: int) -> int:
        """Where leaf ``i``'s columns start in the row."""
        return sum(self.widths[:i])

    @functools.cached_property
    def published(self) -> dict[int, int]:
        """Each publishing node's first row of the shared table."""
        out, rows = {}, 0
        for k, node in enumerate(self.nodes):
            if node.publishes:
                out[k] = rows
                rows += node.n
        return out

    @property
    def table_rows(self) -> int:
        return max(1, sum(self.nodes[k].n for k in self.published))

    def rows(self, k: int) -> np.ndarray:
        """Node ``k``'s trajectories' rows of the table, one column per upstream."""
        return np.stack(
            [self.published[a] + local for a, local in self.nodes[k].links], axis=1
        ).astype(np.int32)

    def copies(self, copies: int) -> _Graph:
        """The graph with ``copies`` ensembles side by side, copy ``b`` of trajectory ``i`` at ``b * N + i``."""

        def tiled(local: np.ndarray, n_up: int) -> np.ndarray:
            return (np.arange(copies)[:, None] * n_up + local[None, :]).reshape(-1)

        def weights(settings: SolveSettings) -> SolveSettings:
            w = settings.error_weights
            if w is None or np.ndim(w) != 2:
                return settings
            return replace(settings, error_weights=np.tile(np.asarray(w), (copies, 1)))

        nodes = tuple(
            replace(
                node,
                batch=(copies * node.n,),
                settings=weights(node.settings),
                links=tuple(
                    (a, tiled(local, self.nodes[a].n)) for a, local in node.links
                ),
                lineage={
                    a: tiled(local, self.nodes[a].n)
                    for a, local in node.lineage.items()
                },
            )
            for node in self.nodes
        )
        return replace(self, nodes=nodes)


def _placeholder_table() -> tuple[jax.Array, jax.Array]:
    return jnp.zeros((1, 1, 1), _precision.jnp_real()), jnp.zeros((1, 1), jnp.int32)


# --- the launches --------------------------------------------------------------------------

CONCURRENT = True
"""Whether the blocks share one launch. ``False`` launches them one after
another, upstream first, which the tests compare against."""

Raw = Any  # a node's (hist, quantities, stats)


def _launch(graph: _Graph, specs, arrays) -> list[Raw]:
    """Every node's raw output from ``arrays``, a ``(y0, t, p)`` per node.

    ``specs`` holds each node's sensitivity spec (or ``None``), and the
    arrays are the joint ones of a directional solve.
    """
    if CONCURRENT:
        return _concurrent(graph, specs, arrays)
    return _sequential(graph, specs, arrays)


def _sequential(graph: _Graph, specs, arrays) -> list[Raw]:
    """One launch per node, upstream first, each reader reading the finished table."""
    from modax._solve import _run

    if any(node.system.dense_nodes for node in graph.nodes):
        raise NotImplementedError("node_times needs the blocks in one launch")
    out, tables = [], []
    width = 1
    for k, (node, spec, (y0, t, p)) in enumerate(zip(graph.nodes, specs, arrays)):
        table, rows = _placeholder_table()
        if node.reads:
            table = jnp.concatenate(
                [jnp.pad(x, ((0, 0), (0, 0), (0, width - x.shape[-1]))) for x in tables]
            )
            rows = jnp.asarray(graph.rows(k))
        result = _run(
            node.system,
            y0,
            t,
            p,
            table,
            rows,
            options=replace(node.options, spec=spec),
            settings=node.settings,
            return_stats=graph.return_stats,
            capacity=graph.capacity if node.publishes else 0,
        )
        if node.publishes:
            result, nodes = result
            tables.append(nodes)
            width = max(width, nodes.shape[-1])
        out.append(result)
    return out


def _concurrent(graph: _Graph, specs, arrays) -> list[Raw]:
    """Every node in one launch (:func:`~modax._generated.make_graph_kernel`)."""
    from modax._jax_common import prepare_inputs
    from modax._jax_numba_custom_call import (
        ABI_ARRAY,
        ABI_SCALAR_F32,
        ABI_SCALAR_F64,
        ABI_SCALAR_I32,
        ffi_abi_call,
    )
    from modax._numba_common import SolverStats

    real = _precision.jnp_real()
    scalar = ABI_SCALAR_F32 if _precision.is_single() else ABI_SCALAR_F64
    inputs = [
        prepare_inputs(y0, t, p, node.settings, spec)
        for node, spec, (y0, t, p) in zip(graph.nodes, specs, arrays)
    ]
    dirs = [1 + (spec.n_sens if spec is not None else 0) for spec in specs]
    width = max(
        [1]
        + [
            d * (1 + 2 * node.system.n_outputs)
            for node, d in zip(graph.nodes, dirs)
            if node.publishes
        ]
    )
    # Every node fills whole 128-byte cache lines, so a line holds no part of a node not
    # yet written when a reader first loads it, and plain loads through L1 stay right.
    per_line = 128 // jnp.dtype(real).itemsize
    width = -(-width // per_line) * per_line
    options = tuple(
        replace(node.options, spec=spec) for node, spec in zip(graph.nodes, specs)
    )
    launch = _graph_launch(
        tuple(node.system for node in graph.nodes),
        tuple(x.n_params for x in inputs),
        options,
        tuple(x.n for x in inputs),
    )
    n_rows = graph.table_rows
    arrays_in: list[Any] = [jnp.zeros((n_rows,), jnp.int32)]
    kinds: list[int] = [scalar, scalar, scalar, ABI_SCALAR_I32, ABI_ARRAY]
    ints: list[int] = [graph.nodes[0].settings.max_steps]
    outputs: list[Any] = [
        jax.ShapeDtypeStruct((n_rows, graph.capacity, width), real),
        jax.ShapeDtypeStruct((n_rows,), jnp.int32),
    ]
    for k, (node, x, d) in enumerate(zip(graph.nodes, inputs, dirs)):
        arrays_in += [x.y0, x.times, x.params, x.weights]
        kinds += [ABI_ARRAY] * 4 + [ABI_SCALAR_I32]
        ints.append(x.time_rows)
        if node.reads:
            arrays_in.append(jnp.asarray(graph.rows(k)))
            kinds.append(ABI_ARRAY)
        if node.system.dense_nodes:
            arrays_in.append(jnp.asarray(node.node_times))
            kinds.append(ABI_ARRAY)
        counter = jax.ShapeDtypeStruct((x.n,), jnp.int32)
        n_save = x.n_save if node.options.save_history else 1
        hook = node.system.n_hook * d * x.n_save
        outputs += [
            jax.ShapeDtypeStruct((x.n, n_save, x.n_system), real),
            counter,
            counter,
            counter,
            jax.ShapeDtypeStruct((x.n, max(1, hook)), real),
        ]
    settings = graph.nodes[0].settings
    result = ffi_abi_call(
        launch,
        arrays_in,
        outputs,
        input_kinds=kinds,
        scalar_f64_values=(settings.dt0, settings.rtol, settings.atol),
        scalar_i32_values=ints,
        # the counts start from zero, whatever buffer XLA hands the launch
        input_output_aliases={0: 1},
    )
    out = []
    for k, (node, x, d) in enumerate(zip(graph.nodes, inputs, dirs)):
        hist, accepted, rejected, loop, hook_out = result[2 + 5 * k : 7 + 5 * k]
        n_hook = node.system.n_hook
        quantities = None if n_hook == 0 else hook_out.reshape(x.n, x.n_save, d, n_hook)
        stats = SolverStats(
            accepted_steps=accepted, rejected_steps=rejected, loop_steps=loop
        )
        out.append((hist, quantities, stats if graph.return_stats else None))
    return out


@functools.cache
def _graph_launch(systems, n_params, options, ns):
    """Compile, load and size the launch of a graph of blocks."""
    from modax._generated import make_graph_kernel
    from modax._jax_numba_custom_call import CpuLaunch, HipLaunch, make_launch
    from modax._numba_common import solver_argtypes

    # the kernel reads its block size, so every size shares one build
    tpb = int(options[-1].trajectories_per_block)
    kernel = make_graph_kernel(
        systems,
        n_params,
        tuple(
            replace(o, trajectories_per_block=DEFAULT_TRAJECTORIES_PER_BLOCK)
            for o in options
        ),
    )
    if TARGET == "cpu":
        return CpuLaunch(kernel)
    if TARGET == "hip":
        return HipLaunch(kernel, tpb, stages=tuple(int(n) for n in ns))
    real, i32 = _precision.REAL_T, types.int32
    argtypes: list[Any] = [real, real, real, i32, i32[::1]]
    for system in systems:
        argtypes += [real[:, ::1], real[::1], real[:, ::1], real[:, ::1], i32]
        if system.n_inputs:
            argtypes.append(i32[:, ::1])
        if system.dense_nodes:
            argtypes.append(real[::1])
    argtypes += [real[:, :, ::1], i32[::1]]
    for _ in systems:
        argtypes += list(solver_argtypes()[9:])  # hist, the counters, the hook's rows
    blocks = sum((n + tpb - 1) // tpb for n in ns)
    return make_launch(kernel, tuple(argtypes), grid=blocks, block=(tpb, 1, 1))


# --- JAX: vmap and the directional solves ----------------------------------------------------


def _flat_primals(graph: _Graph, y0s, t_span, leaves) -> list[jax.Array]:
    """Every node's ``y0``, save times and parameter row for the launch, in node order."""
    out = []
    for node, y0 in zip(graph.nodes, y0s):
        times = t_span[..., jnp.array([0, -1])] if node.save_ends else t_span
        out += [
            _flat(y0, node.batch),
            times if times.ndim == 1 else _flat(times, node.batch),
            _row(leaves, node.batch, node.foreign),
        ]
    return out


def _triples(flat: Sequence[Any], k: int) -> list[tuple]:
    return [tuple(flat[3 * i : 3 * i + 3]) for i in range(k)]


def _launcher(graph: _Graph):
    """:func:`_launch` without directions, an outer ``jax.vmap`` making it one larger launch.

    Not cached: a graph is built afresh for every solve and hashes by
    identity, so a cache would never hit and would keep every graph alive.
    """
    k = len(graph.nodes)

    @custom_vmap
    def launch(*flat):
        return tuple(_launch(graph, (None,) * k, _triples(flat, k)))

    @launch.def_vmap
    def launch_vmap(axis_size, in_batched, *flat):
        big = graph.copies(axis_size)
        args = [
            _rows_of(a, b, axis_size, graph.nodes[i // 3].n, 1)
            for i, (a, b) in enumerate(zip(flat, in_batched))
        ]
        out = _launcher(big)(*args)
        out = jax.tree_util.tree_map(
            lambda x: x.reshape((axis_size, -1) + x.shape[1:]), out
        )
        return out, jax.tree_util.tree_map(lambda _: True, out)

    return launch


def _joint(x: jax.Array, d: jax.Array, n: int) -> jax.Array:
    """``x`` ``(N, k)`` followed by the directions ``d``, ``(N, D, k)`` or ``(D, k)``, per row."""
    d = jnp.broadcast_to(d, (n,) + d.shape[-2:]).astype(x.dtype)
    return jnp.concatenate([x, d.reshape(n, -1)], axis=-1)


def _along(graph: _Graph, n_dirs: int, primals, directions):
    """Every node along ``n_dirs`` directions: the raw primals, and the tangents.

    ``primals`` holds each node's ``(y0, t, p)`` and ``directions`` its
    ``(dy0, dp)``, each ``(N, n_dirs, k)`` or ``(n_dirs, k)``. Every node
    integrates every direction, so a reader's directions find their
    upstream's tangents beside its outputs. With ``max_directions_per_thread``
    the directions split into groups, and the whole graph runs once per
    group, side by side in one launch.
    """
    k = graph.max_directions_per_thread
    groups = 1 if k is None else -(-n_dirs // k)
    if groups == 1:
        return _along_one(graph, n_dirs, primals, directions)
    width = -(-n_dirs // groups)
    spare = groups * width - n_dirs
    big = graph.copies(groups)

    def split(d, n):
        # (..., n_dirs, k) to (groups * n, width, k), copy-major
        d = jnp.asarray(d)
        d = jnp.pad(d, [(0, 0)] * (d.ndim - 2) + [(0, spare), (0, 0)])
        d = d.reshape(d.shape[:-2] + (groups, width, d.shape[-1]))
        if d.ndim == 3:
            return jnp.repeat(d, n, axis=0)
        return jnp.moveaxis(d, 1, 0).reshape(groups * n, width, d.shape[-1])

    tiled = [
        tuple(_rows_of(a, False, groups, node.n, 1) for a in arrays)
        for node, arrays in zip(graph.nodes, primals)
    ]
    grouped = [
        tuple(split(d, node.n) for d in pair)
        for node, pair in zip(graph.nodes, directions)
    ]
    primal, tangent = _along_one(big, width, tiled, grouped)
    primal = [
        jax.tree_util.tree_map(lambda x, n=node.n: x[:n], p)
        for node, p in zip(graph.nodes, primal)
    ]

    def ungroup(x, n):
        # (groups * n, n_save, width, k) to (n, n_save, n_dirs, k)
        x = jnp.moveaxis(x.reshape((groups, n) + x.shape[1:]), 0, 2)
        return x.reshape((n, x.shape[1], groups * width) + x.shape[4:])[:, :, :n_dirs]

    tangent = [
        jax.tree_util.tree_map(lambda x, n=node.n: ungroup(x, n), t)
        for node, t in zip(graph.nodes, tangent)
    ]
    return primal, tangent


def _along_one(graph: _Graph, n_dirs: int, primals, directions):
    """:func:`_along` with every direction in its trajectory's thread."""
    specs, arrays = [], []
    for node, (y0, t, p), (dy0, dp) in zip(graph.nodes, primals, directions):
        specs.append(
            SensitivitySpec(node.n_vars, graph.row_width, n_dirs, node.error_control)
        )
        arrays.append((_joint(y0, dy0, node.n), t, _joint(p, dp, node.n)))
    raw = _launch(graph, specs, arrays)
    primal, tangent = [], []
    for node, (hist, q, stats) in zip(graph.nodes, raw):
        n = node.n_vars
        primal.append((hist[..., :n], None if q is None else q[:, :, :1], stats))
        tangent.append(
            (
                hist[..., n:].reshape(hist.shape[:-1] + (n_dirs, n)),
                None if q is None else q[:, :, 1:],
            )
        )
    return primal, tangent


def _directional(graph: _Graph):
    """``(primals, directions) -> (raw primals, tangents)``, ``vmap`` over directions adding columns."""
    k = len(graph.nodes)

    def unpack(flat):
        directions = [tuple(flat[3 * k + 2 * i : 3 * k + 2 * i + 2]) for i in range(k)]
        return _triples(flat, k), directions

    @functools.cache
    def solver(n_dirs: int):
        @custom_vmap
        def run(*flat):
            return _along(graph, n_dirs, *unpack(flat))

        @run.def_vmap
        def run_vmap(axis_size, in_batched, *flat):
            if any(in_batched[: 3 * k]):
                # other ensembles: side by side in one launch, each with its directions
                big = graph.copies(axis_size)

                def node_of(i):
                    return i // 3 if i < 3 * k else (i - 3 * k) // 2

                args = [
                    _rows_of(
                        a,
                        b,
                        axis_size,
                        graph.nodes[node_of(i)].n,
                        1 if i < 3 * k else 2,
                    )
                    for i, (a, b) in enumerate(zip(flat, in_batched))
                ]
                out = _directional(big)(n_dirs)(*args)
                out = jax.tree_util.tree_map(
                    lambda x: x.reshape((axis_size, -1) + x.shape[1:]), out
                )
                return out, jax.tree_util.tree_map(lambda _: True, out)
            folded = [
                fold_directions(d, b, axis_size)
                for d, b in zip(flat[3 * k :], in_batched[3 * k :])
            ]
            primal, tangent = solver(axis_size * n_dirs)(*flat[: 3 * k], *folded)
            tangent = unfold_tangents(tangent, axis_size, n_dirs)
            return (primal, tangent), (
                jax.tree_util.tree_map(lambda _: False, primal),
                jax.tree_util.tree_map(lambda _: True, tangent),
            )

        # The launch takes its directions as data, so its own derivative is
        # another launch: one more direction through every block, and every
        # tangent's derivative along it. Outside custom_vmap, as the solve's rule.
        @jax.custom_jvp
        def differentiable(*flat):
            return run(*flat)

        @functools.partial(differentiable.defjvp, symbolic_zeros=True)
        def second_rule(primals, tangents):
            if not all(isinstance(tangents[3 * i + 1], SymbolicZero) for i in range(k)):
                raise NotImplementedError(
                    "differentiating a modax solve with respect to t_span is not supported"
                )
            moving = [t for t in tangents if not isinstance(t, SymbolicZero)]
            if not moving:
                out = run(*primals)
                return out, jax.tree_util.tree_map(_zero_tangent, out)
            if _reverse_mode(moving):
                raise NotImplementedError(REVERSE_OVER_DERIVATIVE)
            real = _precision.jnp_real()

            def held(i):
                like = jnp.asarray(primals[i])
                if isinstance(tangents[i], SymbolicZero):
                    return jnp.zeros(like.shape, real)[..., None, :]
                return jnp.asarray(tangents[i], real)[..., None, :]

            outer = [held(3 * i + j) for i in range(k) for j in (0, 2)]
            seeds = [held(3 * k + j) for j in range(2 * k)]
            (primal, tangent), (d_primal, d_tangent) = _second_order(graph)(n_dirs, 1)(
                *primals, *outer, *seeds
            )
            both = [
                _one_outer((p, None), dp, dt)
                for p, dp, dt in zip(primal, d_primal, d_tangent)
            ]
            return (primal, tangent), ([b[0] for b in both], [b[1] for b in both])

        return differentiable

    return solver


# --- second order: a derivative of the directional launch --------------------------------------


def _second_along_one(
    graph: _Graph, n_in: int, n_out: int, primals, directions, outer, seeds
):
    """Every node along ``n_in`` directions, ``n_out`` more and every pair of the two, in each trajectory's thread."""
    pairs = second_order_pairs(n_in, n_out)
    specs, arrays = [], []
    for node, (y0, t, p), (dy0, dp), (oy0, op), (ddy0, ddp) in zip(
        graph.nodes, primals, directions, outer, seeds
    ):
        specs.append(
            SensitivitySpec(
                node.n_vars,
                graph.row_width,
                n_in + n_out,
                node.error_control,
                pairs,
            )
        )

        def joint(x, d, o, dd, n=node.n):
            parts = [x] + [
                jnp.broadcast_to(a, (n,) + a.shape[-core:])
                .astype(x.dtype)
                .reshape(n, -1)
                for a, core in ((d, 2), (o, 2), (dd, 3))
            ]
            return jnp.concatenate(parts, axis=-1)

        arrays.append((joint(y0, dy0, oy0, ddy0), t, joint(p, dp, op, ddp)))
    raw = _launch(graph, specs, arrays)
    out = [
        split_second_order(
            hist.reshape(hist.shape[:-1] + (-1, node.n_vars)), q, stats, n_in, n_out
        )
        for node, (hist, q, stats) in zip(graph.nodes, raw)
    ]
    return (
        ([o[0][0] for o in out], [o[0][1] for o in out]),
        ([o[1][0] for o in out], [o[1][1] for o in out]),
    )


def _second_along(
    graph: _Graph, n_in: int, n_out: int, primals, directions, outer, seeds
):
    """:func:`_second_along_one`, in threads of one outer direction and as many inner ones as ``max_directions_per_thread`` columns hold.

    The whole graph then runs once per group of inner directions and outer
    direction, side by side in one launch, copy ``g * n_out + j`` holding
    group ``g`` and outer direction ``j``.
    """
    cap = graph.max_directions_per_thread
    if cap is None:
        return _second_along_one(graph, n_in, n_out, primals, directions, outer, seeds)
    width = second_order_width(cap, n_in)
    inner = -(-n_in // width)
    copies = inner * n_out
    if copies == 1:
        return _second_along_one(graph, n_in, n_out, primals, directions, outer, seeds)
    spare = inner * width - n_in
    big = graph.copies(copies)

    def inner_of(d, n):
        d = jnp.broadcast_to(d, (n,) + d.shape[-2:])
        d = jnp.pad(d, ((0, 0), (0, spare), (0, 0)))
        d = jnp.moveaxis(d.reshape(n, inner, width, d.shape[-1]), 1, 0)
        d = jnp.broadcast_to(d[:, None], (inner, n_out, n, width, d.shape[-1]))
        return d.reshape(copies * n, width, d.shape[-1])

    def outer_of(d, n):
        d = jnp.moveaxis(jnp.broadcast_to(d, (n,) + d.shape[-2:]), 1, 0)
        d = jnp.broadcast_to(d[None], (inner, n_out, n, d.shape[-1]))
        return d.reshape(copies * n, 1, d.shape[-1])

    def pairs_of(d, n):
        d = jnp.broadcast_to(d, (n,) + d.shape[-3:])
        d = jnp.pad(d, ((0, 0), (0, spare), (0, 0), (0, 0)))
        d = d.reshape(n, inner, width, n_out, d.shape[-1])
        d = jnp.transpose(d, (1, 3, 0, 2, 4))
        return d.reshape(copies * n, width, 1, d.shape[-1])

    tiled = [
        tuple(_rows_of(a, False, copies, node.n, 1) for a in arrays)
        for node, arrays in zip(graph.nodes, primals)
    ]

    def each(fn, pairs_):
        return [
            tuple(fn(d, node.n) for d in pair)
            for node, pair in zip(graph.nodes, pairs_)
        ]

    (primal, tangent), (d_primal, d_tangent) = _second_along_one(
        big,
        width,
        1,
        tiled,
        each(inner_of, directions),
        each(outer_of, outer),
        each(pairs_of, seeds),
    )
    tree_map = jax.tree_util.tree_map

    def collect(node, p, t, dp, dt):
        n = node.n

        def grid(x):
            return x.reshape((inner, n_out, n) + x.shape[1:])

        def per_inner(x):
            # (copies * n, n_save, width, k) to (n, n_save, n_in, k)
            x = jnp.transpose(grid(x)[:, 0], (1, 2, 0, 3, 4))
            return x.reshape(x.shape[:2] + (inner * width,) + x.shape[4:])[:, :, :n_in]

        def per_outer(x):
            # (copies * n, n_save, 1, k) to (n, n_save, n_out, k)
            return jnp.transpose(grid(x)[0, :, :, :, 0], (1, 2, 0, 3))

        def per_pair(x):
            # (copies * n, n_save, width, 1, k) to (n, n_save, n_in, n_out, k)
            x = jnp.transpose(grid(x)[:, :, :, :, :, 0], (2, 3, 0, 4, 1, 5))
            return x.reshape(x.shape[:2] + (inner * width,) + x.shape[4:])[:, :, :n_in]

        return (
            tree_map(lambda x: x[:n], p),
            tree_map(per_inner, t),
            tree_map(per_outer, dp),
            tree_map(per_pair, dt),
        )

    out = [
        collect(node, p, t, dp, dt)
        for node, p, t, dp, dt in zip(graph.nodes, primal, tangent, d_primal, d_tangent)
    ]
    return (
        ([o[0] for o in out], [o[1] for o in out]),
        ([o[2] for o in out], [o[3] for o in out]),
    )


def _second_order(graph: _Graph):
    """``(primals, directions, outer directions, seeds)`` to the directional launch and its derivative along the outer ones.

    Each node takes a ``(dy0, dp)`` of inner directions, ``(N, n_in, k)`` or
    ``(n_in, k)``, one of outer directions, and one of second-order seeds,
    ``(N, n_in, n_out, k)`` or shared: the derivative of each inner direction
    along each outer one. ``vmap`` over the inner or the outer directions adds
    columns, and over anything else ensembles.
    """
    k = len(graph.nodes)

    def unpack(flat):
        def pairs_from(start):
            return [tuple(flat[start + 2 * i : start + 2 * i + 2]) for i in range(k)]

        return (
            _triples(flat, k),
            pairs_from(3 * k),
            pairs_from(5 * k),
            pairs_from(7 * k),
        )

    @functools.cache
    def solver(n_in: int, n_out: int):
        @custom_vmap
        def run(*flat):
            return _second_along(graph, n_in, n_out, *unpack(flat))

        @run.def_vmap
        def run_vmap(axis_size, in_batched, *flat):
            primals = any(in_batched[: 3 * k])
            inner = any(in_batched[3 * k : 5 * k])
            outer = any(in_batched[5 * k : 7 * k])
            d, o, s = (
                list(zip(flat[a:b], in_batched[a:b]))
                for a, b in ((3 * k, 5 * k), (5 * k, 7 * k), (7 * k, 9 * k))
            )
            if not primals and inner and not outer:
                out = solver(axis_size * n_in, n_out)(
                    *flat[: 3 * k],
                    *(fold_directions(a, b, axis_size) for a, b in d),
                    *flat[5 * k : 7 * k],
                    *(fold_pairs(a, b, axis_size, outer=False) for a, b in s),
                )
                (primal, tangent), (d_primal, d_tangent) = out
                tangent = unfold_tangents(tangent, axis_size, n_in)
                d_tangent = unfold_tangents(d_tangent, axis_size, n_in)
                return ((primal, tangent), (d_primal, d_tangent)), _batched_like(
                    ((primal, False), (tangent, True)),
                    ((d_primal, False), (d_tangent, True)),
                )
            if not primals and outer and not inner:
                out = solver(n_in, axis_size * n_out)(
                    *flat[: 5 * k],
                    *(fold_directions(a, b, axis_size) for a, b in o),
                    *(fold_pairs(a, b, axis_size, outer=True) for a, b in s),
                )
                (primal, tangent), (d_primal, d_tangent) = out
                d_primal = unfold_tangents(d_primal, axis_size, n_out)
                d_tangent = unfold_outer(d_tangent, axis_size, n_out)
                return ((primal, tangent), (d_primal, d_tangent)), _batched_like(
                    ((primal, False), (tangent, False)),
                    ((d_primal, True), (d_tangent, True)),
                )
            # other ensembles, each with its own directions, side by side in one launch
            big = graph.copies(axis_size)

            def node_and_core(i):
                if i < 3 * k:
                    return i // 3, 1
                return ((i - 3 * k) // 2) % k, 2 if i < 7 * k else 3

            args = [
                _rows_of(
                    a,
                    b,
                    axis_size,
                    graph.nodes[node_and_core(i)[0]].n,
                    node_and_core(i)[1],
                )
                for i, (a, b) in enumerate(zip(flat, in_batched))
            ]
            out = _second_order(big)(n_in, n_out)(*args)
            out = jax.tree_util.tree_map(
                lambda x: x.reshape((axis_size, -1) + x.shape[1:]), out
            )
            return out, jax.tree_util.tree_map(lambda _: True, out)

        return run

    return solver


# --- the derivative rule ---------------------------------------------------------------------


def _make_graph_fn(graph: _Graph):
    """The solve of blocks as a function of ``(*y0s, t_span, *leaves)``, with its JVP rule."""
    directional = _directional(graph)
    nodes, k = graph.nodes, len(graph.nodes)
    widths = graph.widths

    @jax.custom_jvp
    def fn(*args):
        y0s, t_span, leaves = args[:k], args[k], args[k + 1 :]
        return tuple(_launcher(graph)(*_flat_primals(graph, y0s, t_span, leaves)))

    @functools.partial(fn.defjvp, symbolic_zeros=True)
    def rule(primals, tangents):
        y0s = [jnp.asarray(a) for a in primals[:k]]
        t_span = jnp.asarray(primals[k])
        leaves = [jnp.asarray(a) for a in primals[k + 1 :]]
        dy0s, dt_span, dleaves = tangents[:k], tangents[k], tangents[k + 1 :]
        if not isinstance(dt_span, SymbolicZero):
            raise NotImplementedError(
                "differentiating a modax solve with respect to t_span is not supported"
            )
        live = [i for i, d in enumerate(dleaves) if not isinstance(d, SymbolicZero)]
        moving = [b for b, d in enumerate(dy0s) if not isinstance(d, SymbolicZero)]
        args = _flat_primals(graph, y0s, t_span, leaves)
        if not (moving or live):
            out = tuple(_launcher(graph)(*args))
            return out, jax.tree_util.tree_map(_zero_tangent, out)
        if _reverse_mode([dy0s[b] for b in moving] + [dleaves[i] for i in live]):
            return _transposed(args, dy0s, dleaves, moving, live)
        real = _precision.jnp_real()
        dirs = []
        for b, node in enumerate(nodes):
            dy0 = (
                _flat(jnp.asarray(dy0s[b], real), node.batch)[:, None, :]
                if b in moving
                else jnp.zeros((1, node.n_vars), real)
            )
            own = [i for i in live if i not in node.foreign]
            if own:
                dp = jnp.concatenate(
                    [
                        _flat(jnp.asarray(dleaves[i], real), node.batch)[:, None, :]
                        if i in own
                        else jnp.zeros((node.n, 1, widths[i]), real)
                        for i in range(len(leaves))
                    ],
                    axis=-1,
                )
            else:
                dp = jnp.zeros((1, graph.row_width), real)
            dirs += [dy0, dp]
        out, tangent = directional(1)(*args, *dirs)
        return tuple(out), tuple(
            (t[0][:, :, 0], t[1], jax.tree_util.tree_map(_zero_tangent, o[2]))
            for o, t in zip(out, tangent)
        )

    def _transposed(args, dy0s, dleaves, moving, live):
        """Reverse mode: a unit direction per moving input of the solve, then the contraction JAX transposes."""
        real = _precision.jnp_real()
        # the columns: each moving block's state, then each live leaf's
        groups = [("y0", b, nodes[b].n_vars) for b in moving] + [
            ("leaf", i, widths[i]) for i in live
        ]
        n_columns = sum(w for _, _, w in groups)
        du = [np.zeros((n_columns, node.n_vars)) for node in nodes]
        dp = [np.zeros((n_columns, graph.row_width)) for _ in nodes]
        column = 0
        for kind, which, w in groups:
            eye = np.eye(w)
            if kind == "y0":
                du[which][column : column + w] = eye
            else:
                o = graph.offset(which)
                for b, node in enumerate(nodes):
                    if which not in node.foreign:
                        dp[b][column : column + w, o : o + w] = eye
            column += w
        units = [jnp.asarray(x, real) for pair in zip(du, dp) for x in pair]
        out, tangent = directional(n_columns)(*args, *units)

        def theta(b):
            node = nodes[b]
            parts = []
            for kind, which, w in groups:
                if kind == "y0" and which in node.lineage:
                    d = _flat(jnp.asarray(dy0s[which]), nodes[which].batch)
                    parts.append(d[node.lineage[which]])
                elif kind == "leaf" and which not in node.foreign:
                    parts.append(_flat(jnp.asarray(dleaves[which]), node.batch))
                else:
                    parts.append(jnp.zeros((node.n, w)))
            return jnp.concatenate(parts, axis=-1)

        tangents = []
        for b, (o, t) in enumerate(zip(out, tangent)):
            dtheta = theta(b)
            hist = jnp.einsum("nscv,nc->nsv", t[0], dtheta).astype(o[0].dtype)
            q = (
                None
                if t[1] is None
                else jnp.einsum("nsco,nc->nso", t[1], dtheta)[:, :, None].astype(
                    o[0].dtype
                )
            )
            tangents.append((hist, q, jax.tree_util.tree_map(_zero_tangent, o[2])))
        return tuple(out), tuple(tangents)

    return fn


# --- the solve -------------------------------------------------------------------------------


def _lanes(n_trajectories: int) -> int:
    """Trajectories per CUDA block when the caller names none: 32, or 16 or 8 for a small ensemble.

    A lane keeps kilobytes in local memory, so the 32 lanes of a warp overflow
    their SM's L1 and wait on L2. An ensemble too small to give every SM a
    full warp leaves SMs idle anyway, and its lanes run faster in more warps
    of fewer lanes each: an ensemble of a hundred trajectories of a large
    stiff system solves 16 percent faster in warps of 8. Each lane's
    arithmetic is its own, so the results do not change.
    """
    if TARGET != "cuda":
        # a lane is a loop iteration on the CPU, and nothing has measured an AMD device
        return DEFAULT_TRAJECTORIES_PER_BLOCK
    from numba_cuda_mlir import cuda

    sms = cuda.get_current_device().MULTIPROCESSOR_COUNT  # ty: ignore[unresolved-attribute]
    lanes = DEFAULT_TRAJECTORIES_PER_BLOCK
    while lanes > 8 and n_trajectories <= sms * lanes // 2:
        lanes //= 2
    return lanes


def _upstream_first(blocks: tuple[Block, ...]) -> tuple[int, ...]:
    """The blocks' indices with every block after those it reads.

    Raises:
        ValueError: A block reads one outside the solve, or the reads loop.
    """
    index = {id(b): i for i, b in enumerate(blocks)}
    for block in blocks:
        for up in block.upstreams:
            if id(up) not in index:
                raise ValueError("a block reads a block that is not in the solve")
    order: list[int] = []
    state = [0] * len(blocks)  # 0 unseen, 1 on the path, 2 placed

    def visit(i: int) -> None:
        if state[i] == 2:
            return
        if state[i] == 1:
            raise ValueError("the blocks' reads form a loop")
        state[i] = 1
        for up in blocks[i].upstreams:
            visit(index[id(up)])
        state[i] = 2
        order.append(i)

    for i in range(len(blocks)):
        visit(i)
    return tuple(order)


def solve_blocks(
    blocks: Sequence[Block],
    y0: Sequence[ArrayLike],
    t_span: ArrayLike,
    params: Params,
    *,
    rtol: float,
    atol: float,
    first_step: float | None,
    max_steps: int,
    error_weights: Sequence[ArrayLike | None] | None,
    return_stats: bool,
    sens_error_control: SensErrorControl,
    max_directions_per_thread: int | None,
    trajectories_per_block: int | None,
    max_registers: int | None,
    cache: bool,
) -> tuple[Any, ...]:
    """:func:`modax.solve` of a list of blocks; see there."""
    from modax._generated import state_outputs
    from modax._solve import _system

    blocks = tuple(blocks)
    if not blocks or not all(isinstance(b, Block) for b in blocks):
        raise TypeError("a solve of several systems takes a list of modax.Block")
    y0 = tuple(y0)
    if len(y0) != len(blocks):
        raise ValueError("a solve of blocks takes one y0 per block")
    weights = (None,) * len(blocks) if error_weights is None else tuple(error_weights)
    if len(weights) != len(blocks):
        raise ValueError("a solve of blocks takes one error_weights per block")
    order = _upstream_first(blocks)
    index = {id(b): i for i, b in enumerate(blocks)}
    place = {i: k for k, i in enumerate(order)}  # a caller's index to its node's
    read = {index[id(up)] for block in blocks for up in block.upstreams}

    leaves = param_leaves(params)
    widths = tuple(int(leaf.shape[-1]) for leaf in leaves)
    row_width = sum(widths)
    real = _precision.jnp_real()
    t_span = jnp.asarray(t_span, real)
    t_lead = _lead(t_span)
    tpb = (
        DEFAULT_TRAJECTORIES_PER_BLOCK
        if trajectories_per_block is None
        else int(trajectories_per_block)
    )

    nodes: list[_Node] = []
    n_outputs: list[int] = []
    for k, i in enumerate(order):
        block = blocks[i]
        y = jnp.asarray(y0[i], real)
        n = int(y.shape[-1])
        ups = [place[index[id(up)]] for up in block.upstreams]
        try:
            # a block's ensemble is its y0's and its upstreams'; one nothing reads takes
            # every parameter's too, and a parameter that would widen it is foreign
            shapes = [_lead(y), t_lead, *(nodes[a].batch for a in ups)]
            if i not in read:
                shapes += [_lead(leaf) for leaf in leaves]
            batch = tuple(jnp.broadcast_shapes(*shapes))
        except ValueError as e:
            raise ValueError(
                "the batch shapes of the blocks' y0, t_span and params do not broadcast"
            ) from e
        foreign = tuple(
            j
            for j, leaf in enumerate(leaves)
            if _trimmed(jnp.broadcast_shapes(_lead(leaf), batch)) != _trimmed(batch)
        )
        batch = batch or (1,)

        def local(a: int, batch: tuple[int, ...] = batch) -> np.ndarray:
            return np.broadcast_to(
                np.arange(nodes[a].n).reshape(nodes[a].batch), batch
            ).reshape(-1)

        links = tuple((a, local(a)) for a in ups)
        lineage: dict[int, np.ndarray] = {k: np.arange(int(np.prod(batch)))}
        for a, rows in links:
            for ancestor, up_rows in nodes[a].lineage.items():
                lineage.setdefault(ancestor, up_rows[rows])

        method = Rodas5P() if block.method is None else block.method
        if not isinstance(method, (Rodas5P, Tsit5, Auto)):
            raise TypeError(f"method must be Rodas5P, Tsit5 or Auto, got {method!r}")
        if block.save_hook is None and not block.save_history:
            raise ValueError(
                "save_history=False needs a save_hook to consume the saves"
            )
        widths_in = tuple(n_outputs[a] for a in ups)
        n_inputs = sum(widths_in)
        n_hook = (
            0
            if block.save_hook is None
            else quantity_count(block.save_hook, n, row_width, n_inputs)
        )
        # what readers read: the save hook's quantities, or the state without one
        outputs, m = None, 0
        if i in read:
            hooked = block.save_hook is not None
            outputs = block.save_hook if hooked else state_outputs(n, n_inputs > 0)
            m = n_hook if hooked else n
        n_outputs.append(m)
        pattern = (
            None if block.sparsity is None else normalize_sparsity(block.sparsity, n)
        )
        # nodes inside the steps only for a block someone reads
        dense = block.node_times is not None and i in read
        picked = ()
        if block.save_states is not None:
            picked = tuple(sorted({int(j) for j in block.save_states}))
            if block.save_hook is None or not picked:
                raise ValueError("save_states needs a save_hook and at least one state")
            if picked[0] < 0 or picked[-1] >= n:
                raise ValueError(f"save_states must lie in [0, {n}), got {picked}")
        control = block.sens_error_control
        control = sens_error_control if control is None else control
        check_error_control(control)
        system = _system(
            block.rhs,
            n,
            pattern,
            block.save_hook,
            n_hook,
            outputs,
            m,
            widths_in,
            dense,
            picked,
        )
        options = KernelOptions(
            method=method,
            trajectories_per_block=tpb,
            max_registers=max_registers,
            save_history=bool(block.save_history),
            cache=bool(cache),
        )
        w = weights[i]
        if w is not None and np.ndim(w) > 1:
            w = np.asarray(w)
            w = np.broadcast_to(w, batch + w.shape[-1:]).reshape(-1, w.shape[-1])
        nodes.append(
            _Node(
                system=system,
                options=options,
                settings=SolveSettings(rtol, atol, first_step, max_steps, w),
                batch=batch,
                n_vars=n,
                foreign=foreign,
                links=links,
                lineage=lineage,
                node_times=None
                if not dense
                else np.asarray(block.node_times, _precision.REAL_NP),
                error_control=control,
                save_ends=bool(block.save_ends),
            )
        )

    if trajectories_per_block is None:
        lanes = _lanes(sum(node.n for node in nodes))
        nodes = [
            replace(node, options=replace(node.options, trajectories_per_block=lanes))
            for node in nodes
        ]
    graph = _Graph(
        nodes=tuple(nodes),
        widths=widths,
        capacity=1 + max([blocks[i].max_nodes for i in read] + [1]),
        return_stats=return_stats,
        max_directions_per_thread=max_directions_per_thread,
    )
    raw = _make_graph_fn(graph)(
        *(jnp.asarray(y0[i], real) for i in order), t_span, *leaves
    )
    results: list[Any] = [None] * len(blocks)
    for k, i in enumerate(order):
        hist, quantities, stats = raw[k]
        batch = nodes[k].batch
        out: tuple[Any, ...] = (hist,)
        if quantities is not None:
            out += (quantities[:, :, 0],)
        if return_stats:
            out += (stats,)
        if len(batch) > 1:
            out = jax.tree_util.tree_map(lambda a: a.reshape(batch + a.shape[1:]), out)
        results[i] = out[0] if len(out) == 1 else out
    return tuple(results)
