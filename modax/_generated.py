"""The generated kernel: one system, stepped by Rodas5P, Tsit5 or a switch between them.

:func:`make_generated_kernel` builds the kernel of one :class:`System`, and
:func:`make_graph_kernel` one kernel for a graph of them (:mod:`modax._blocks`).
Every :func:`modax.solve` runs on one of the two.

* **Auto.** The warp, not the lane, picks each step's method: Rodas5P when
  any lane about to step wants it, on a stiffness estimate.
* **Inputs.** A system that reads others takes their outputs from a table
  of the nodes they publish at their steps, whose piecewise cubic a lane
  evaluates at every time the step evaluates the right-hand side
  (:func:`stage_times`). So the step sees what the upstream does inside it,
  however long it is, and so does its error estimate. The lane's local
  parameter row holds each input's value and slope at one time, and each
  stage swaps its own in.

Forward sensitivities. The lane carries a column per direction. Each
direction's parameter seed is its window of the parameter row plus the
values and slopes of the inputs' tangents, which the table holds beside
the values, so ``df/du du/dtheta`` comes out of the same forward sweep as
``J S + J_p``.
"""

from __future__ import annotations

import functools
import math
import sys
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from modax import _precision
from modax import _rodas5P as R
from modax import _tsit5 as T
from modax._codegen import exec_source, tuple_store
from modax._methods import (
    TSIT5_STABILITY_SIZE,
    Auto,
    Ordering,
    method_parts,
    option_or,
)
from modax._numba_common import SAFETY, PIDGains, as_cuda_device
from modax._sensitivity import (
    SensitivitySpec,
    make_second_tangent,
    make_tangent,
    make_third_tangent,
    own_params,
)
from modax._sparse_direct import sparse_direct_solver_for
from modax._sparsity import Pattern, dense_jacobian
from modax._target import (
    TARGET,
    consteval,
    cuda,
    jit_kernel,
    kernel_lines,
    kernel_names,
    types,
)
from modax._target import DeviceFunction as MLIRDispatcher

if TARGET == "cuda":
    from modax import _cuda_extras  # noqa: F401  (cuda.threadfence)

# --- the user's description -----------------------------------------------------------


@dataclass(frozen=True, eq=False)
class System:
    """What the generated kernel integrates.

    Args:
        rhs: ``rhs(y, t, p) -> tuple`` of the ``n`` rates, or
            ``rhs(y, t, p, u)`` with inputs, ``u`` the tuple of their values.
        n: The number of states.
        sparsity: The Jacobian's pattern, dense when ``None``.
        hook: ``hook(y, t, p[, u]) -> tuple`` of ``n_hook`` quantities to
            keep at every save.
        n_hook: The length of the tuple ``hook`` returns.
        outputs: ``outputs(y, t, p) -> tuple`` of ``n_outputs`` quantities
            the kernel publishes at its start and after every accepted step,
            with their slopes, for another system to read as its inputs.
        n_outputs: The length of the tuple ``outputs`` returns.
        upstreams: How many inputs each upstream supplies, empty for a system
            that reads none. ``u`` holds the first upstream's, then the
            next's, each read from that upstream's rows of the table.
        dense_nodes: Whether the kernel also publishes nodes at given times
            inside its steps, from its continuous extension (the kernel's
            ``node_times`` argument).
        save_states: The states ``hook`` reads, increasing, or empty for
            every state. A Rodas5P solve without history or sensitivities
            then evaluates only these at a save, and the hook sees NaN in
            the others.
    """

    rhs: Callable[..., tuple[float, ...]]
    n: int
    sparsity: Pattern | None = None
    hook: Callable[..., tuple[float, ...]] | None = None
    n_hook: int = 0
    outputs: Callable[..., tuple[float, ...]] | None = None
    n_outputs: int = 0
    upstreams: tuple[int, ...] = ()
    dense_nodes: bool = False
    save_states: tuple[int, ...] = ()

    @property
    def n_inputs(self) -> int:
        """How many inputs the callbacks read, 0 without an upstream."""
        return sum(self.upstreams)


# --- the plan: layout and bookkeeping ---------------------------------------------------


@dataclass(frozen=True)
class _Plan:
    """The layout of one system's kernel: its directions and, with inputs, their block."""

    system: System
    n_params: int
    p_local: int  # the local parameter row's length
    n_sens: int  # the columns beside the state: the directions', then the pairs'
    dir_param_col: tuple[int, ...]  # where each column's window starts in the row
    n_dp: int  # the parameters a direction moves, 0 without directions
    pairs: tuple[tuple[int, int], ...] = ()  # each second-order column's directions
    times: tuple[float, ...] = (1.0,)  # where a step reads its inputs, after its start

    @property
    def n(self) -> int:
        return self.system.n

    @property
    def ns(self) -> int:
        return self.n_sens

    @property
    def n1(self) -> int:
        """The directions: the first-order columns."""
        return self.n_sens - len(self.pairs)

    @property
    def n2(self) -> int:
        """The second-order columns, one per pair."""
        return len(self.pairs)

    @property
    def size(self) -> int:
        return self.n * (1 + self.ns)

    @property
    def m(self) -> int:
        """The inputs the system reads from a table, 0 without one."""
        return self.system.n_inputs

    @property
    def mq(self) -> int:
        return self.m * (1 + self.ns)

    @property
    def hslot(self) -> int:
        """Where the inputs' block starts in the local parameter row."""
        return self.n_params

    @property
    def pattern(self) -> Pattern | None:
        return self.system.sparsity


@dataclass(frozen=True)
class _Method:
    """The solve's method resolved: which steps the system takes, with what options."""

    kind: str  # "rodas", "tsit5" or "auto"
    lu_fp32: bool  # the Rodas5P factorisation in single precision
    rodas_gains: PIDGains
    tsit_gains: PIDGains
    auto: Auto | None = None
    ordering: Ordering = "amd"  # the sparse LU's fill-reducing permutation
    stage_loop: bool = False  # the Rodas5P stages in a loop, not unrolled
    fuse_stages: bool = False  # each stage's right-hand side straight into its rows

    @property
    def implicit(self) -> bool:
        return self.kind in ("rodas", "auto")

    @property
    def explicit(self) -> bool:
        return self.kind in ("tsit5", "auto")


def resolve_method(plan: _Plan, options) -> _Method:
    """The solve's method with its options: which steps the system takes.

    An option one method of an ``Auto`` leaves ``None`` takes the other's,
    and failing that the default.
    """
    method = options.method
    rodas, tsit = method_parts(method)
    kind = (
        "auto"
        if isinstance(method, Auto)
        else ("rodas" if rodas is not None else "tsit5")
    )
    if kind == "auto" and plan.ns > 0:
        raise NotImplementedError(
            f"forward sensitivities through an explicit ({type(method).__name__}) step are not implemented"
        )
    return _Method(
        kind=kind,
        lu_fp32=option_or(rodas, "lu_precision", "fp32") == "fp32",
        rodas_gains=option_or(rodas, "gains", option_or(tsit, "gains", PIDGains())),
        tsit_gains=option_or(tsit, "gains", option_or(rodas, "gains", PIDGains())),
        auto=method if isinstance(method, Auto) else None,
        ordering=option_or(rodas, "ordering", "amd"),
        stage_loop=bool(option_or(rodas, "stage_loop", False)),
        fuse_stages=bool(option_or(rodas, "fuse_stages", False)),
    )


# The times after a step's start at which each method evaluates the right-hand side, as
# fractions of the step, its end last.
_RODAS_TIMES = tuple(sorted({float(c) for c in (R.C2, R.C3, R.C4, R.C5)})) + (1.0,)
_TSIT_TIMES = tuple(sorted({float(c) for c in (T.C2, T.C3, T.C4, T.C5)} - {1.0})) + (
    1.0,
)


def stage_times(method) -> tuple[float, ...]:
    """Where a step of ``method`` reads its inputs, increasing, after its start."""
    rodas, tsit = method_parts(method)
    times: set[float] = set()
    if rodas is not None:
        times |= set(_RODAS_TIMES)
    if tsit is not None:
        times |= set(_TSIT_TIMES)
    return tuple(sorted(times))


SENS_FLOOR = 1e-3
"""The size, relative to the state, below which ``sens_error_control="scaled"`` stops scaling.

A derivative starts at zero, and one that is still far smaller than it will be
is not worth resolving to its own size. Without a floor DISCO-EB's ``P(k)``
took 15 times as long to differentiate in the helium fraction, and single
precision could not resolve the smallest. From 1e-2 to 1e-4 its derivatives
in five parameters came out within 0.4 percent of the converged ones
(2026-12-28)."""


def _table(seq) -> np.ndarray:
    """``seq`` as an int32 index table, ``(-1,)`` when empty."""
    return np.asarray(seq or (-1,), dtype=np.int32)


def _layer(plan, c) -> int:
    """The layer of the inputs at fraction ``c`` of a step: 0 for its start."""
    return 0 if c == 0.0 else plan.times.index(float(c)) + 1


def plan_system(
    system: System, n_params: int, spec: SensitivitySpec | None, times=(1.0,)
) -> _Plan:
    """Lay the system out: its directions and, with inputs, their block.

    The local parameter row is the launch's row followed by the inputs'
    block: a time, then the value and the slope of every input there. Every
    direction moves the whole initial state, the parameters and the inputs.
    """
    n_sens = spec.n_sens if spec is not None else 0
    if spec is not None:
        own_params(n_params, spec)  # the row holds the parameters and directions
    dir_param_col = (
        tuple(spec.direction_offset(k) for k in range(n_sens)) if spec else ()
    )
    n_dp = spec.n_params if spec is not None else 0
    p_local = n_params + (1 + 2 * system.n_inputs if system.n_inputs else 0)
    pairs = spec.pairs if spec is not None else ()
    return _Plan(system, n_params, p_local, n_sens, dir_param_col, n_dp, pairs, times)


# --- generated wrappers: the upstream quantities as polynomials of t ------------------


def _wrap(plan: _Plan, fn, width: int) -> MLIRDispatcher:
    """``(y, t, p) -> fn(y, t, p, q)``: ``fn`` with the inputs read from their block in ``p``."""
    hslot, m = plan.hslot, plan.m
    callback = as_cuda_device(fn)

    def wrapped(y, t, p):
        # zero but in the derivative in t: the block is written for the time it is read at
        lag = t - p[hslot]
        q = ()
        for j in consteval(range(m)):
            q = q + (p[hslot + 1 + j] + lag * p[hslot + 1 + m + j],)
        return callback(y, t, p, q)

    # numba-cuda-mlir cannot return a one-tuple from a called device function
    return cuda.jit(
        device=True,
        inline="never" if width > 1 else "always",
        experimental_ast_transforms=True,
    )(wrapped)


def _wrap_rhs(plan: _Plan) -> MLIRDispatcher:
    """``rhs(y, t, p)``: the right-hand side, with its inputs read from ``p`` when it has any."""
    if not plan.m:
        return as_cuda_device(plan.system.rhs)
    return _wrap(plan, plan.system.rhs, plan.n)


# --- shared device functions ------------------------------------------------------


def _can_sleep() -> bool:
    """Whether the compile target has PTX's ``nanosleep``, which came with sm_70."""
    if TARGET != "cuda":
        return True  # a stand-in that does nothing (modax._target)
    from modax._jax_numba_custom_call import compile_target

    return compile_target() >= (7, 0)


@functools.cache
def _waits(sleeps: bool) -> tuple[MLIRDispatcher, MLIRDispatcher]:
    """A reader's waits for its upstreams' nodes: ``(wait_for_one, wait_for_nodes)``.

    Between two reads of a row's count a lane sleeps 500 ns. Below sm_70
    (Pascal) PTX has no ``nanosleep`` and the kernel would not link, so
    without ``sleeps`` the lane reads the count again at once.
    """
    SLEEPS = sleeps

    def wait(progress, table, row, t, seen):
        """Wait until row ``row``'s published nodes reach past ``t``, and return their count.

        ``seen`` is the count this lane saw last: while its last node lies past
        ``t`` no atomic is needed. The writer fences its nodes before it raises
        the count, and the fence here orders the loads of the nodes after the
        read of the count. The tail lies far past every time, so a finished row
        always covers ``t``.
        """
        i64 = np.int64
        if seen >= 2:
            last = cuda.ldcg(table, (i64(row), i64(seen - 1), i64(0)))  # ty: ignore[unresolved-attribute]
            if last >= t:
                return seen
        c = cuda.atomic.add(progress, row, 0)  # ty: ignore[unresolved-attribute]
        while c < 2:
            if SLEEPS:
                cuda.nanosleep(500)
            c = cuda.atomic.add(progress, row, 0)  # ty: ignore[unresolved-attribute]
        cuda.threadfence()  # ty: ignore[unresolved-attribute]
        last = cuda.ldcg(table, (i64(row), i64(c - 1), i64(0)))  # ty: ignore[unresolved-attribute]
        while last < t:
            if SLEEPS:
                cuda.nanosleep(500)
            c = cuda.atomic.add(progress, row, 0)  # ty: ignore[unresolved-attribute]
            cuda.threadfence()  # ty: ignore[unresolved-attribute]
            last = cuda.ldcg(table, (i64(row), i64(c - 1), i64(0)))  # ty: ignore[unresolved-attribute]
        return c

    wait_one = cuda.jit(device=True)(wait)

    def wait_all(progress, table, rows_i, t, seen):
        """``wait`` for each upstream row of a lane, ``seen`` per row."""
        for u in range(rows_i.shape[0]):
            seen[u] = wait_one(progress, table, rows_i[u], t, seen[u])

    # Out of line, so the kernel's own loop keeps its shape: a large reader sits
    # at the register cap, and the waits written into its loop cost it half its
    # speed whether or not they ever ran. A lane that reads one upstream waits
    # with the first, and one that reads several with the second.
    return (
        cuda.jit(device=True, inline="never")(wait),
        cuda.jit(device=True, inline="never")(wait_all),
    )


@functools.cache
def one_table_eval_fn(m: int, ns: int) -> MLIRDispatcher:
    """The inputs at ``t`` from one upstream's piece between nodes ``j`` and ``j + 1`` of ``row``.

    A lane that reads one upstream keeps its piece in a scalar and searches
    in its own loop, as the kernel did before it read several: a reader at
    the register cap ran 8 percent slower through the general
    :func:`table_eval_fn`. The layout is that function's.
    """
    width = 1 + 2 * m

    @cuda.jit(device=True)
    def table_eval(table, row, j, t, q, q1):
        t0 = table[row, j, 0]
        h = table[row, j + 1, 0] - t0
        s = (t - t0) / h
        s2 = s * s
        s3 = s2 * s
        v0 = 1.0 - 3.0 * s2 + 2.0 * s3
        v1 = h * (s - 2.0 * s2 + s3)
        v2 = 3.0 * s2 - 2.0 * s3
        v3 = h * (s3 - s2)
        d0 = (6.0 * s - 6.0 * s2) / h
        d1 = 1.0 - 4.0 * s + 3.0 * s2
        d3 = 3.0 * s2 - 2.0 * s
        for d in range(1 + ns):
            off = d * width + 1
            for k in range(m):
                c0 = table[row, j, off + k]
                c1 = table[row, j, off + m + k]
                c2 = table[row, j + 1, off + k]
                c3 = table[row, j + 1, off + m + k]
                out = d * m + k
                q[out] = v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3
                q1[out] = d0 * (c2 - c0) + d1 * c1 + d3 * c3

    return table_eval


@functools.cache
def table_eval_fn(widths: tuple[int, ...], ns: int) -> MLIRDispatcher:
    """The inputs at ``t``: each upstream's piece of the table around ``t``, evaluated.

    ``piece_eval(table, rows_i, start, found, t, q, q1)`` searches upstream
    ``u``'s row ``rows_i[u]`` forward from node ``start[u]`` for the piece
    that holds ``t``, stores its first node in ``found[u]``, and evaluates
    it. A node holds, for the values and then for every direction's
    tangents, a time (the values' alone is read), the upstream's ``m_u``
    values and ``m_u`` slopes. The piece is the cubic Hermite interpolant of
    its two nodes. This writes the value and slope at ``t`` of every input,
    the values' first and then each direction's, ``u`` holding upstream
    ``0``'s inputs and then the next's. It returns whether any upstream's
    row failed (a value that is not a number).
    """
    m = sum(widths)
    # each upstream's index, input count, node block width and first input
    upstreams = tuple(
        (u, mu, 1 + 2 * mu, sum(widths[:u])) for u, mu in enumerate(widths)
    )

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def piece_eval(table, rows_i, start, found, t, q, q1):
        failed = False
        for u, mu, block, offset in consteval(upstreams):
            row = rows_i[u]
            j = start[u]
            while table[row, j + 1, 0] < t:
                j += 1
            found[u] = j
            t0 = table[row, j, 0]
            h = table[row, j + 1, 0] - t0
            s = (t - t0) / h
            s2 = s * s
            s3 = s2 * s
            v0 = 1.0 - 3.0 * s2 + 2.0 * s3
            v1 = h * (s - 2.0 * s2 + s3)
            v2 = 3.0 * s2 - 2.0 * s3
            v3 = h * (s3 - s2)
            d0 = (6.0 * s - 6.0 * s2) / h
            d1 = 1.0 - 4.0 * s + 3.0 * s2
            d3 = 3.0 * s2 - 2.0 * s
            for d in range(1 + ns):
                off = d * block + 1
                for k in range(mu):
                    c0 = table[row, j, off + k]
                    c1 = table[row, j, off + mu + k]
                    c2 = table[row, j + 1, off + k]
                    c3 = table[row, j + 1, off + mu + k]
                    out = d * m + offset + k
                    q[out] = v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3
                    q1[out] = d0 * (c2 - c0) + d1 * c1 + d3 * c3
            if math.isnan(q[offset]):
                failed = True
        return failed

    return piece_eval


@functools.cache
def column_error_fn(n: int, columns: int) -> MLIRDispatcher:
    """``column_error(y, new, err, weights, atol, rtol)``: the largest squared error of a sensitivity column.

    ``y`` and ``new`` are the joint state at the step's ends, ``err`` its
    error estimate and ``weights`` the state's. Each column is held to
    ``rtol``, and to ``atol`` in units of its own size: its largest component,
    each relative to its state's own ``atol / rtol + |y|``. Scaling a
    parameter scales its column and its tolerance alike, so the steps do not
    depend on a parameter's units until the size falls to :data:`SENS_FLOOR`. Taking the largest
    column rather than the mean keeps one derivative's error from hiding
    behind the others'.
    """

    @cuda.jit(device=True)
    def column_error(y, new, err, weights, atol, rtol):
        largest = 0.0
        for c in range(1, columns):
            size = SENS_FLOOR
            for j in range(n):
                if weights[j] > 0.0:
                    r = c * n + j
                    state = max(math.fabs(y[j]), math.fabs(new[j]))
                    s = max(math.fabs(y[r]), math.fabs(new[r]))
                    size = max(size, rtol * s / (atol + rtol * state))
            total = 0.0
            for j in range(n):
                r = c * n + j
                s = max(math.fabs(y[r]), math.fabs(new[r]))
                e = weights[j] * err[r] / (atol * size + rtol * s)
                total += e * e
            largest = max(largest, total)
        return largest

    return column_error


def stage_reader(plan: _Plan) -> MLIRDispatcher:
    """``read_stages`` of every upstream: :func:`_upstream_stage_reader`, one call each."""
    widths = plan.system.upstreams
    readers = tuple(
        (
            u,
            _upstream_stage_reader(widths, u, plan.ns, plan.times),
        )
        for u in range(len(widths))
    )
    if len(readers) == 1:
        return readers[0][1]

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def read_every(table, rows_i, jqs, t, h, hseed):
        for u, read in consteval(readers):
            read(table, rows_i[u], jqs[u], t, h, hseed)

    return read_every


@functools.cache
def _upstream_stage_reader(
    widths: tuple[int, ...], u: int, ns: int, times: tuple[float, ...]
) -> MLIRDispatcher:
    """Write upstream ``u``'s values at the step's inner stage times into ``hseed``.

    ``read_stages(table, row, j, t, h, hseed)`` searches forward from node
    ``j``. Each value is the table's own, whatever the length of the step,
    so what the upstream does inside a step reaches its error estimate.
    """
    m, mu, start = sum(widths), widths[u], sum(widths[:u])
    block = 1 + 2 * mu
    inputs = tuple(range(start, start + mu))
    inner = tuple((c, (3 + k) * m) for k, c in enumerate(times[:-1]))

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def read_stages(table, row, j, t, h, hseed):
        for c, layer in consteval(inner):
            at = t + c * h
            while table[row, j + 1, 0] < at:
                j += 1
            t0 = table[row, j, 0]
            w = table[row, j + 1, 0] - t0
            s = (at - t0) / w
            s2 = s * s
            s3 = s2 * s
            v0 = 1.0 - 3.0 * s2 + 2.0 * s3
            v1 = w * (s - 2.0 * s2 + s3)
            v2 = 3.0 * s2 - 2.0 * s3
            v3 = w * (s3 - s2)
            for i in consteval(inputs):
                k = 1 + i - start
                hseed[ns, layer + i] = (
                    v0 * table[row, j, k]
                    + v1 * table[row, j, k + mu]
                    + v2 * table[row, j + 1, k]
                    + v3 * table[row, j + 1, k + mu]
                )
            for d in range(ns):
                off = (d + 1) * block
                for i in consteval(inputs):
                    k = off + 1 + i - start
                    hseed[d, layer + i] = (
                        v0 * table[row, j, k]
                        + v1 * table[row, j, k + mu]
                        + v2 * table[row, j + 1, k]
                        + v3 * table[row, j + 1, k + mu]
                    )

    return read_stages


def _make_hook(plan: _Plan, seed) -> MLIRDispatcher | None:
    """The kernel's save hook: the system's quantities at a save, then their tangents.

    It stores ``n_hook * (1 + n_sens)`` numbers per save: the values, then
    for every direction ``dq = (dq/dy) S + (dq/dp) dp + (dq/du) du``, one
    forward sweep seeded as the right-hand side's are.
    """
    system = plan.system
    if system.hook is None:
        return None
    n, ns, n_out, P_LOCAL = plan.n, plan.ns, int(system.n_hook), plan.p_local
    fn = _wrap(plan, system.hook, n_out) if plan.m else as_cuda_device(system.hook)
    width = n_out * (1 + ns)
    put = tuple_store(n_out)
    if ns == 0:

        @cuda.jit(device=True)
        def save_hook(save_idx, y, t, p_local, acc, pbuf, hseed):
            put(fn(y, t, p_local), acc, n_out * save_idx)

        return save_hook

    tangent_of = make_tangent(fn, n_out, n, P_LOCAL)
    if plan.n2:
        return _hook_with_pairs(fn, tangent_of, seed, plan, put)

    @cuda.jit(device=True)
    def save_hook_and_tangents(save_idx, y, t, p_local, acc, pbuf, hseed):
        base = width * save_idx
        put(fn(y[0:n], t, p_local), acc, base)
        tan = cuda.local.array(n_out, _precision.REAL_T)
        for kk in range(ns):
            column = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent_of(tan, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            out = base + n_out * (1 + kk)
            for j in range(n_out):
                acc[out + j] = tan[j]

    return save_hook_and_tangents


def _pair_tables(plan: _Plan) -> tuple[np.ndarray, np.ndarray]:
    """Each second-order column's two directions, as index tables."""
    return _table([a for a, _ in plan.pairs]), _table([b for _, b in plan.pairs])


def _hook_with_pairs(fn, tangent_of, seed, plan: _Plan, put) -> MLIRDispatcher:
    """The save hook of a system with second-order columns.

    After the values and each direction's tangent it stores, for the pair
    ``(a, b)`` with column ``h``, ``D2 q [(s_a, 0, dp_a), (s_b, 0, dp_b)] +
    D q [(h, 0, ddp)]``: one forward-over-forward sweep.
    """
    n, n1, n2, P_LOCAL = plan.n, plan.n1, plan.n2, plan.p_local
    n_out = int(plan.system.n_hook)
    width = n_out * (1 + plan.ns)
    second_of = make_second_tangent(fn, n_out, n, P_LOCAL)
    first_t, second_t = _pair_tables(plan)

    @cuda.jit(device=True)
    def save_hook_and_second(save_idx, y, t, p_local, acc, pbuf, hseed):
        base = width * save_idx
        put(fn(y[0:n], t, p_local), acc, base)
        tan = cuda.local.array(n_out, _precision.REAL_T)
        for kk in range(n1):
            column = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent_of(tan, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            out = base + n_out * (1 + kk)
            for j in range(n_out):
                acc[out + j] = tan[j]
        pa = cuda.local.array(P_LOCAL, _precision.REAL_T)
        pb = cuda.local.array(P_LOCAL, _precision.REAL_T)
        for jj in range(n2):
            a = cuda.const.array_like(first_t)[jj]
            b = cuda.const.array_like(second_t)[jj]
            ca = n + a * n
            cb = n + b * n
            ch = n + (n1 + jj) * n
            seed(a, p_local, pa, hseed)
            seed(b, p_local, pb, hseed)
            seed(n1 + jj, p_local, pbuf, hseed)
            second_of(
                tan,
                y[0:n],
                t,
                p_local,
                y[ca : ca + n],
                0.0,
                pa,
                y[cb : cb + n],
                0.0,
                pb,
                y[ch : ch + n],
                0.0,
                pbuf,
            )
            out = base + n_out * (1 + n1 + jj)
            for j in range(n_out):
                acc[out + j] = tan[j]

    return save_hook_and_second


def _make_publisher(
    plan: _Plan, write, seed
) -> tuple[MLIRDispatcher, MLIRDispatcher] | None:
    """The kernel's node writers: the system's outputs and their slopes, ``(publish, publish_at)``.

    ``publish(c, y, t, ...)`` takes the rates from the right-hand side, at a
    step's end, and ``publish_at(c, y, t, ..., fz)`` from the caller, at a
    time inside a step whose continuous extension gives them.

    Node ``c`` of the lane's row holds, for the values and then for every
    direction, a time (the values' alone is meaningful), the ``m`` outputs
    and their ``m`` slopes: the layout a reader's table has. The slope of
    ``q(y(t), t, p)`` is ``D q [(f, 1, 0)]``, one forward sweep along the
    rates. A direction's tangent is ``dq = D q [(s, 0, dp)]`` and its slope
    the time derivative of that,

        D2 q [(s, 0, dp), (f, 1, 0)] + D q [(s', 0, 0)],

    with ``s' = J s + J_p dp`` the direction's rates, one forward-over-forward
    sweep. So a reader interpolates every direction with the cubic Hermite
    through exact values and slopes, as it does the values.
    """
    system = plan.system
    if system.outputs is None:
        return None
    n, ns, m, P_LOCAL = plan.n, plan.ns, int(system.n_outputs), plan.p_local

    # a system that reads inputs publishes what it computes of them too: the
    # outputs read the inputs' block, so the time sweep takes in du/dt
    fn = _wrap(plan, system.outputs, m) if plan.m else as_cuda_device(system.outputs)
    tangent_of = make_tangent(fn, m, n, P_LOCAL)
    put = tuple_store(m)
    if ns == 0:

        @cuda.jit(device=True)
        def publish_at(c, y, t, p_local, nodes, pbuf, hseed, zero, fz):
            nodes[c, 0] = t
            put(fn(y[0:n], t, p_local), nodes[c], 1)
            tan = cuda.local.array(m, _precision.REAL_T)
            tangent_of(tan, y[0:n], t, p_local, fz[0:n], 1.0, zero[0:P_LOCAL])
            for j in range(m):
                nodes[c, 1 + m + j] = tan[j]

    else:
        publish_at = _publisher_with_tangents(fn, tangent_of, seed, plan, put)

    @cuda.jit(device=True)
    def publish(c, y, t, p_local, nodes, pbuf, hseed, zero, fz):
        write(y, t, p_local, fz, pbuf, hseed, zero)
        publish_at(c, y, t, p_local, nodes, pbuf, hseed, zero, fz)

    return publish, publish_at


def _publisher_with_tangents(fn, tangent_of, seed, plan: _Plan, put) -> MLIRDispatcher:
    """``publish_at`` of a system with directions: the values' node, then every direction's."""
    n, ns, m, P_LOCAL = plan.n, plan.ns, int(plan.system.n_outputs), plan.p_local
    block = 1 + 2 * m
    second_of = make_second_tangent(fn, m, n, P_LOCAL)
    if plan.n2:
        return _publisher_with_pairs(fn, tangent_of, second_of, seed, plan, put)

    @cuda.jit(device=True)
    def publish_with_tangents(c, y, t, p_local, nodes, pbuf, hseed, zero, fz):
        nodes[c, 0] = t
        put(fn(y[0:n], t, p_local), nodes[c], 1)
        tan = cuda.local.array(m, _precision.REAL_T)
        tangent_of(tan, y[0:n], t, p_local, fz[0:n], 1.0, zero[0:P_LOCAL])
        for j in range(m):
            nodes[c, 1 + m + j] = tan[j]
        for kk in range(ns):
            column = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent_of(tan, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            off = (1 + kk) * block
            nodes[c, off] = 0.0
            for j in range(m):
                nodes[c, off + 1 + j] = tan[j]
            second_of(
                tan,
                y[0:n],
                t,
                p_local,
                y[column : column + n],
                0.0,
                pbuf,
                fz[0:n],
                1.0,
                zero[0:P_LOCAL],
                fz[column : column + n],
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(m):
                nodes[c, off + 1 + m + j] = tan[j]

    return publish_with_tangents


def _publisher_with_pairs(
    fn, tangent_of, second_of, seed, plan: _Plan, put
) -> MLIRDispatcher:
    """``publish_at`` of a system with second-order columns.

    A pair's block holds ``d2q = D2 q [u_a, u_b] + D q [(h, 0, ddp)]``, with
    ``u_a = (s_a, 0, dp_a)``, and its slope, the time derivative of that along
    the joint flow: the third-order sweep with the rates of the state and of
    the three columns as its last four directions.
    """
    n, n1, n2, m, P_LOCAL = (
        plan.n,
        plan.n1,
        plan.n2,
        int(plan.system.n_outputs),
        plan.p_local,
    )
    block = 1 + 2 * m
    first_t, second_t = _pair_tables(plan)
    third_of = make_third_tangent(fn, m, n, P_LOCAL)

    @cuda.jit(device=True)
    def publish_with_pairs(c, y, t, p_local, nodes, pbuf, hseed, zero, fz):
        nodes[c, 0] = t
        put(fn(y[0:n], t, p_local), nodes[c], 1)
        tan = cuda.local.array(m, _precision.REAL_T)
        tangent_of(tan, y[0:n], t, p_local, fz[0:n], 1.0, zero[0:P_LOCAL])
        for j in range(m):
            nodes[c, 1 + m + j] = tan[j]
        for kk in range(n1):
            column = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent_of(tan, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            off = (1 + kk) * block
            nodes[c, off] = 0.0
            for j in range(m):
                nodes[c, off + 1 + j] = tan[j]
            second_of(
                tan,
                y[0:n],
                t,
                p_local,
                y[column : column + n],
                0.0,
                pbuf,
                fz[0:n],
                1.0,
                zero[0:P_LOCAL],
                fz[column : column + n],
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(m):
                nodes[c, off + 1 + m + j] = tan[j]
        pa = cuda.local.array(P_LOCAL, _precision.REAL_T)
        pb = cuda.local.array(P_LOCAL, _precision.REAL_T)
        for jj in range(n2):
            a = cuda.const.array_like(first_t)[jj]
            b = cuda.const.array_like(second_t)[jj]
            ca = n + a * n
            cb = n + b * n
            ch = n + (n1 + jj) * n
            seed(a, p_local, pa, hseed)
            seed(b, p_local, pb, hseed)
            seed(n1 + jj, p_local, pbuf, hseed)
            off = (1 + n1 + jj) * block
            nodes[c, off] = 0.0
            second_of(
                tan,
                y[0:n],
                t,
                p_local,
                y[ca : ca + n],
                0.0,
                pa,
                y[cb : cb + n],
                0.0,
                pb,
                y[ch : ch + n],
                0.0,
                pbuf,
            )
            for j in range(m):
                nodes[c, off + 1 + j] = tan[j]
            third_of(
                tan,
                y[0:n],
                t,
                p_local,
                y[ca : ca + n],
                0.0,
                pa,
                y[cb : cb + n],
                0.0,
                pb,
                y[ch : ch + n],
                0.0,
                pbuf,
                fz[0:n],
                1.0,
                zero[0:P_LOCAL],
                fz[ca : ca + n],
                0.0,
                zero[0:P_LOCAL],
                fz[cb : cb + n],
                0.0,
                zero[0:P_LOCAL],
                fz[ch : ch + n],
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(m):
                nodes[c, off + 1 + m + j] = tan[j]

    return publish_with_pairs


@functools.cache
def tail_fn(m: int, n_blocks: int) -> MLIRDispatcher:
    """The node after a lane's last: its values, without slope, a long time later.

    A reader's search for the piece around a time then stops at the last
    node without a count. A lane that did not reach its end (``failed``)
    leaves values that are not numbers instead, so a reader past where it
    stopped stops too rather than reading the last values on.
    """
    block = 1 + 2 * m

    @cuda.jit(device=True)
    def tail(c, nodes, t0, failed):
        last = nodes[c - 1, 0]
        nodes[c, 0] = last + 1.0e6 * (math.fabs(last) + math.fabs(t0) + 1.0)
        for d in range(1, n_blocks):
            nodes[c, d * block] = 0.0
        for d in range(n_blocks):
            off = d * block
            for j in range(m):
                v = nodes[c - 1, off + 1 + j]
                if failed:
                    v = math.nan
                nodes[c, off + 1 + j] = v
                nodes[c, off + 1 + m + j] = 0.0

    return tail


# --- the system's device functions --------------------------------------------------


# One device function ``select(s, ...)`` that calls ``fns[s](...)``, for the stage
# loop. Every coefficient of a stage function is a literal and every loop in it has a
# constant trip count, so it lowers to straight-line arithmetic. The stage number only
# picks the function. A single function indexing the tableau by the stage number ran
# a 42-state solve 40% slower. The compiler has no ``*args`` for an inlined closure,
# so each argument list has its own selector.


def _select_advance(fns) -> MLIRDispatcher:
    """``advance(s, u, y, k_stages)``: ``fns[s](u, y, k_stages)``."""
    first, last = tuple(enumerate(fns[:-1])), fns[-1]

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def advance(s, u, y, k_stages):
        for i, fn in consteval(first):
            if s == i:
                fn(u, y, k_stages)
        if s >= consteval(len(first)):
            last(u, y, k_stages)

    return advance


def _select_stage(fns) -> MLIRDispatcher:
    """``one_stage(s, lu, ...)``: ``fns[s](lu, ...)``."""
    first, last = tuple(enumerate(fns[:-1])), fns[-1]

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def one_stage(
        s,
        lu,
        ipiv,
        rhs_buf,
        k_stages,
        work,
        dT,
        y,
        p_local,
        t,
        dt_use,
        inv_dt,
        pbuf,
        hseed,
        zero,
    ):
        for i, fn in consteval(first):
            if s == i:
                fn(
                    lu,
                    ipiv,
                    rhs_buf,
                    k_stages,
                    work,
                    dT,
                    y,
                    p_local,
                    t,
                    dt_use,
                    inv_dt,
                    pbuf,
                    hseed,
                    zero,
                )
        if s >= consteval(len(first)):
            last(
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )

    return one_stage


def _rows(coeff_rows):
    return tuple(tuple(float(c) for c in row) for row in coeff_rows)


def _jacobian_inf_norm(plan: _Plan, structure) -> MLIRDispatcher:
    """``||J||_inf`` from the negated Jacobian in its slots: its largest absolute row sum."""
    n = plan.n
    pattern = plan.pattern or tuple(tuple(range(n)) for _ in range(n))
    rows = tuple(
        tuple(int(structure.slot(r, c)) for c in pattern[r])
        for r in range(n)
        if pattern[r]
    )
    real = _precision.REAL_NP

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def jacobian_inf_norm(neg_a):
        largest = 0.0
        for slots in consteval(rows):
            row = math.fabs(real(neg_a[consteval(slots[0])]))
            for slot in consteval(slots[1:]):
                row = row + math.fabs(real(neg_a[slot]))
            if row > largest:
                largest = row
        return largest

    return jacobian_inf_norm


def _explicit_functions(plan: _Plan, write, turn) -> dict[str, Any]:
    """The device functions of the Tsit5 steps (the directions ride along as extra rows).

    ``k`` is ``(7, n)``. Row 0 holds ``f(t, y)`` on entry (first same as last:
    the previous step's row 6, or the node's rate), rows 1..6 the stages, and
    row 6 the rate at the candidate ``u``. As in Rodas5P, the stages are
    unrolled into the step (``tstep``).
    """
    n, size = plan.n, plan.size
    rows = _rows(
        (
            (T.A21,),
            (T.A31, T.A32),
            (T.A41, T.A42, T.A43),
            (T.A51, T.A52, T.A53, T.A54),
            (T.A61, T.A62, T.A63, T.A64, T.A65),
            (T.B1, T.B2, T.B3, T.B4, T.B5, T.B6),
        )
    )
    c_t = (T.C2, T.C3, T.C4, T.C5, T.C6, T.C7)

    def make_combine(s):
        row = rows[s - 1]

        @cuda.jit(device=True)
        def combine(u, y, k, h):
            for j in range(size):
                acc = row[0] * k[0, j]
                for r in range(1, s):
                    acc += row[r] * k[r, j]
                u[j] = y[j] + h * acc

        return combine

    # Unrolled like the Rodas5P stages, and inlined into the kernel: each stage's
    # combination, its time and whether it is the sixth, whose state is kept
    steps = tuple(
        (make_combine(s), float(c_t[s - 1]), s, s == 5, _layer(plan, c_t[s - 1]))
        for s in range(1, 7)
    )

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def tstep(y, u, g6, k, fbuf, p_local, t, h, pbuf, hseed, zero):
        """One Tsit5 step from ``(t, y)`` with ``k[0] = f(t, y)``: the candidate in ``u``, its rate in ``k[6]``."""
        for combine, c, s, sixth, layer in consteval(steps):
            combine(u, y, k, h)
            if consteval(sixth):
                # the sixth stage's state, at t + h like the candidate
                for j in range(n):
                    g6[j] = u[j]
            turn(layer, t + c * h, p_local, hseed)
            write(u, t + c * h, p_local, k[s], pbuf, hseed, zero)

    E = (T.E1, T.E2, T.E3, T.E4, T.E5, T.E6, T.E7)

    @cuda.jit(device=True)
    def terr(k, h, err):
        """The embedded error estimate, ``h sum_i e_i k_i``."""
        for j in range(size):
            err[j] = h * (
                E[0] * k[0, j]
                + E[1] * k[1, j]
                + E[2] * k[2, j]
                + E[3] * k[3, j]
                + E[4] * k[4, j]
                + E[5] * k[5, j]
                + E[6] * k[6, j]
            )

    @cuda.jit(device=True)
    def teig(u, g6, k):
        """The largest eigenvalue magnitude, ``max_j |k7_j - k6_j| / |u_j - g6_j|`` (Hairer and Wanner II, p. 22).

        A row whose rate differs while its state matches to the last bit counts as
        (practically) infinitely stiff, as OrdinaryDiffEq.jl's division makes it.
        At a stability-limited step the two states can agree to rounding while the
        stiff rows' rates do not.
        """
        largest = 0.0
        for j in range(n):
            # branch-free (the LLVM 7 translation rejects what numba makes of the branches):
            # 0 where neither moved, huge where only the rate did
            ratio = math.fabs(k[6, j] - k[5, j]) / max(math.fabs(u[j] - g6[j]), 1.0e-30)
            if ratio > largest:
                largest = ratio
        return largest

    @cuda.jit(device=True)
    def tdense(y, k, h, theta, out):
        """Tsit5's continuous extension at ``t + theta h``."""
        b1 = (
            -1.0530884977290216
            * theta
            * (theta - 1.3299890189751412)
            * (theta * theta - 1.4364028541716351 * theta + 0.7139816917074209)
        )
        b2 = (
            0.1017
            * theta
            * theta
            * (theta * theta - 2.1966568338249754 * theta + 1.2949852507374631)
        )
        b3 = (
            2.490627285651252793
            * theta
            * theta
            * (theta * theta - 2.38535645472061657 * theta + 1.57803468208092486)
        )
        b4 = (
            -16.54810288924490272
            * (theta - 1.21712927295533244)
            * (theta - 0.61620406037800089)
            * theta
            * theta
        )
        b5 = (
            47.37952196281928122
            * (theta - 1.203071208372362603)
            * (theta - 0.658047292653547382)
            * theta
            * theta
        )
        b6 = (
            -34.87065786149660974
            * (theta - 1.2)
            * (theta - 0.666666666666666667)
            * theta
            * theta
        )
        b7 = 2.5 * (theta - 1.0) * (theta - 0.6) * theta * theta
        for j in range(size):
            out[j] = y[j] + h * (
                b1 * k[0, j]
                + b2 * k[1, j]
                + b3 * k[2, j]
                + b4 * k[3, j]
                + b5 * k[4, j]
                + b6 * k[5, j]
                + b7 * k[6, j]
            )

    return {
        "tstep": tstep,
        "terr": terr,
        "teig": teig,
        "tdense": tdense,
    }


def _step_functions(plan: _Plan, meth: _Method) -> dict[str, Any]:
    """The device functions of the system's steps, by the names the kernel calls them."""
    n, size, ns = plan.n, plan.size, plan.ns
    P_LOCAL = plan.p_local
    lu_dtype = np.float32 if meth.lu_fp32 else _precision.REAL_NP
    rhs = _wrap_rhs(plan)
    put_rates = tuple_store(n)
    tangent = make_tangent(rhs, n, n, P_LOCAL)
    # None without directions; the device code calls it only in branches it
    # compiles for a system with some, which ty cannot see.
    second: Any = make_second_tangent(rhs, n, n, P_LOCAL) if ns > 0 else None
    # -- seeds: the direction's dp plus the values and slopes of the inputs' tangents
    N_DP = plan.n_dp
    dpc_t = _table(plan.dir_param_col)
    N_BLOCK = 2 * plan.m
    BLOCK = plan.hslot + 1

    if N_BLOCK:

        @cuda.jit(device=True)
        def seed(kk, p_local, pbuf, hseed):
            for c in range(P_LOCAL):
                pbuf[c] = 0.0
            col = cuda.const.array_like(dpc_t)[kk]
            for c in range(N_DP):
                pbuf[c] = p_local[col + c]
            for c in range(N_BLOCK):
                pbuf[BLOCK + c] = hseed[kk, c]

    else:

        @cuda.jit(device=True)
        def seed(kk, p_local, pbuf, hseed):
            for c in range(P_LOCAL):
                pbuf[c] = 0.0
            col = cuda.const.array_like(dpc_t)[kk]
            for c in range(N_DP):
                pbuf[c] = p_local[col + c]

    # -- joint right-hand side [f, J S + J_p] and the sensitivity rows' df/dt --------------
    # Without directions the sensitivity loops are left out rather than run
    # zero times: numba types a loop body it never enters, and typing the
    # tangent call builds a derivative of that arity.
    third: Any = make_third_tangent(rhs, n, n, P_LOCAL) if plan.n2 else None
    if plan.n2:
        write, sens_dt = _joint_with_pairs(
            plan, rhs, put_rates, tangent, second, third, seed
        )
    elif ns > 0:

        @cuda.jit(device=True)
        def write(z, t, p_local, out, pbuf, hseed, zero):
            put_rates(rhs(z, t, p_local), out, 0)
            tan = cuda.local.array(n, _precision.REAL_T)
            for kk in range(ns):
                base = n + kk * n
                seed(kk, p_local, pbuf, hseed)
                tangent(tan, z, t, p_local, z[base : base + n], 0.0, pbuf)
                for r in range(n):
                    out[base + r] = tan[r]

        @cuda.jit(device=True)
        def sens_dt(z, t, p_local, dT, pbuf, hseed, zero):
            column = cuda.local.array(n, _precision.REAL_T)
            for kk in range(ns):
                base = n + kk * n
                seed(kk, p_local, pbuf, hseed)
                second(
                    column,
                    z,
                    t,
                    p_local,
                    z[base : base + n],
                    0.0,
                    pbuf,
                    zero[0:n],
                    1.0,
                    zero[0:P_LOCAL],
                    zero[0:n],
                    0.0,
                    zero[0:P_LOCAL],
                )
                for r in range(n):
                    dT[base + r] = column[r]

    else:

        @cuda.jit(device=True)
        def write(z, t, p_local, out, pbuf, hseed, zero):
            put_rates(rhs(z, t, p_local), out, 0)

        @cuda.jit(device=True)
        def sens_dt(z, t, p_local, dT, pbuf, hseed, zero):
            pass

    turn = _turner(plan)
    explicit = _explicit_functions(plan, write, turn) if meth.explicit else {}
    if meth.kind == "tsit5":
        return {
            "write": write,
            "seed": seed,
            "sens_dt": sens_dt,
            "size": size,
            "lu_size": 1,
            "ipiv": 1,
            **explicit,
        }

    # -- the matrix ---------------------------------------------------------------------
    if plan.pattern is None:
        structure = dense_jacobian(n)
        factorize, solve_local = R.dense_lu_solver(n)
        ipiv_size = n
    else:
        solver = sparse_direct_solver_for(plan.pattern, meth.ordering, "never")
        structure = solver.compressed
        factorize, solve_local = solver.factorize_local, solver.solve_local
        ipiv_size = solver.ipiv_size
    store = structure.store_slots()
    lu_size = structure.size
    # the slots no colour sweep writes: the sparse LU's fill-in, an undeclared diagonal
    needs_clear = store is not None and lu_size > int((store >= 0).sum())
    diag_t = np.asarray(structure.diagonal, dtype=np.int32)

    if needs_clear:
        # every colour's sweep overwrites its own slots, so only the rest is cleared
        written = {int(slot) for slot in np.asarray(store).ravel() if slot >= 0}
        cleared = tuple(i for i in range(lu_size) if i not in written)

        @cuda.jit(device=True, experimental_ast_transforms=True)
        def clear(lu):
            for i in consteval(cleared):
                lu[i] = lu_dtype(0.0)

    else:

        @cuda.jit(device=True)
        def clear(lu):
            pass

    jac = R._make_literal_seed_jacobian(
        n_vars=n,
        n_params=P_LOCAL,
        n_colours=structure.n_colours,
        store_table=store,
        seed_table=structure.seed_table(P_LOCAL),
        tangent_of=tangent,
        clear_matrix=clear,
        lu_dtype=lu_dtype,
        inline="never",
    )

    AUTO = meth.kind == "auto"
    if AUTO:
        jinf = _jacobian_inf_norm(plan, structure)
    else:
        # numba types the branch that never runs: a stub keeps the norm out of the build

        @cuda.jit(device=True)
        def jinf(neg_a):
            return 0.0

    # -- one Rodas5P step ---------------------------------------------------------------
    c_rows = _rows(
        (
            (),
            (R.C21,),
            (R.C31, R.C32),
            (R.C41, R.C42, R.C43),
            (R.C51, R.C52, R.C53, R.C54),
            (R.C61, R.C62, R.C63, R.C64, R.C65),
            (R.C71, R.C72, R.C73, R.C74, R.C75, R.C76),
            (R.C81, R.C82, R.C83, R.C84, R.C85, R.C86, R.C87),
        )
    )
    d_row = (R.D1, R.D2, R.D3, R.D4, R.D5, 0.0, 0.0, 0.0)
    a_rows = _rows(
        (
            (R.A21,),
            (R.A31, R.A32),
            (R.A41, R.A42, R.A43),
            (R.A51, R.A52, R.A53, R.A54),
            (R.A61, R.A62, R.A63, R.A64, R.A65),
        )
    )
    T_AFTER = (R.C2, R.C3, R.C4, R.C5, 1.0, 1.0, 1.0)
    GAMMA = R.GAMMA

    if ns == 0:

        @cuda.jit(device=True)
        def stage_solve(
            lu, ipiv, rhs_buf, k_stages, s, work, y, p_local, t, pbuf, hseed, zero
        ):
            solve_local(lu, ipiv, rhs_buf)
            for j in range(n):
                k_stages[s, j] = _precision.REAL_NP(rhs_buf[j])

    else:

        @cuda.jit(device=True)
        def stage_solve(
            lu, ipiv, rhs_buf, k_stages, s, work, y, p_local, t, pbuf, hseed, zero
        ):
            solve_local(lu, ipiv, rhs_buf)
            for j in range(n):
                k_stages[s, j] = _precision.REAL_NP(rhs_buf[j])
            coupling = cuda.local.array(n, _precision.REAL_T)
            k_state = cuda.local.array(n, _precision.REAL_T)
            for j in range(n):
                k_state[j] = _precision.REAL_NP(k_stages[s, j])
            for kk in range(ns):
                base = n + kk * n
                seed(kk, p_local, pbuf, hseed)
                second(
                    coupling,
                    y,
                    t,
                    p_local,
                    y[base : base + n],
                    0.0,
                    pbuf,
                    k_state,
                    0.0,
                    zero[0:P_LOCAL],
                    zero[0:n],
                    0.0,
                    zero[0:P_LOCAL],
                )
                for j in range(n):
                    rhs_buf[j] = lu_dtype(work[base + j] + coupling[j])
                solve_local(lu, ipiv, rhs_buf)
                for j in range(n):
                    k_stages[s, base + j] = _precision.REAL_NP(rhs_buf[j])

    if plan.n2:
        stage_solve = _stage_solve_with_pairs(
            plan, second, third, seed, solve_local, lu_dtype
        )

    # The state rows go to the solver's buffer, the sensitivity rows stay in
    # ``work`` until their own solve -- as two loops, never as a branch
    # choosing between the two arrays, which the compiler turns into a select
    # of memref descriptors that the LLVM 7 translation cannot type.
    # Without sensitivities a stage's right-hand side goes straight into its row of
    # k, which holds the LU's type, and is solved there: no buffer and no copy back.
    # The sensitivity rows still pass through the buffer, one direction at a time.
    IN_PLACE = ns == 0
    BUFFERED = not IN_PLACE

    def make_stage(s):
        c_row = c_rows[s] or (
            0.0,
        )  # stage 0 has no row: its branch is typed, never run
        d = d_row[s]

        @cuda.jit(device=True)
        def row(value, j, k_stages, dT, dt_use, inv_dt):
            """Row ``j`` of the stage's right-hand side, from ``value = f_j(u)``."""
            if d != 0.0:
                value = value + dt_use * d * dT[j]
            if s > 0:
                acc = c_row[0] * k_stages[0, j]
                for k in range(1, s):
                    acc += c_row[k] * k_stages[k, j]
                value = value + acc * inv_dt
            return value

        @cuda.jit(device=True)
        def stage(
            lu,
            ipiv,
            rhs_buf,
            k_stages,
            work,
            dT,
            y,
            p_local,
            t,
            dt_use,
            inv_dt,
            pbuf,
            hseed,
            zero,
        ):
            if IN_PLACE:
                for j in range(n):
                    k_stages[s, j] = lu_dtype(
                        row(work[j], j, k_stages, dT, dt_use, inv_dt)
                    )
                solve_local(lu, ipiv, k_stages[s])
            if BUFFERED:
                for j in range(n):
                    rhs_buf[j] = lu_dtype(row(work[j], j, k_stages, dT, dt_use, inv_dt))
                for j in range(n, size):
                    work[j] = row(work[j], j, k_stages, dT, dt_use, inv_dt)
                stage_solve(
                    lu,
                    ipiv,
                    rhs_buf,
                    k_stages,
                    s,
                    work,
                    y,
                    p_local,
                    t,
                    pbuf,
                    hseed,
                    zero,
                )

        return stage

    # ``u`` after stage ``s``, every index a literal: ``y + sum_k a[s, k] k_k`` for the
    # first five, ``u + k_s`` after. A loop over the state, which the compiler leaves
    # rolled past some forty elements, keeps k, y and u in local memory for the whole
    # step: a 48-state system had them there, a 42-state one in registers.
    def make_advance(s):
        if s >= 5:

            @cuda.jit(device=True, experimental_ast_transforms=True)
            def advance_by_stage(u, y, k_stages):
                for j in consteval(range(size)):
                    u[j] = u[j] + k_stages[s, j]

            return advance_by_stage
        row = a_rows[s]

        @cuda.jit(device=True, experimental_ast_transforms=True)
        def advance(u, y, k_stages):
            for j in consteval(range(size)):
                acc = consteval(row[0]) * k_stages[0, j]
                for r in consteval(range(1, len(row))):
                    acc = acc + consteval(row[r]) * k_stages[r, j]
                u[j] = y[j] + acc

        return advance

    advances = [make_advance(s) for s in range(7)]
    # the loop picks one by the stage number; the unrolled steps call each by name, since
    # numba copies a callee whole into every call site before it prunes the dead branches
    advance = _select_advance(advances)

    # The eight stages unrolled into the step, and the step into the kernel. The
    # compiler shares what stages at one time compute, and a system of 42 states
    # and a short right-hand side ran twice as fast as in a loop.
    stages = [make_stage(s) for s in range(8)]
    # each stage but the last, the advance after it and the time it advances to
    followed = tuple(
        (g, a, float(c), _layer(plan, c))
        for g, a, c in zip(stages[:7], advances, T_AFTER)
    )
    last_stage = stages[7]

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def run_stages(
        u,
        lu,
        ipiv,
        rhs_buf,
        k_stages,
        work,
        dT,
        y,
        p_local,
        t,
        dt_use,
        inv_dt,
        pbuf,
        hseed,
        zero,
    ):
        for stage, advance_to, after, layer in consteval(followed):
            stage(
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )
            advance_to(u, y, k_stages)
            turn(layer, t + after * dt_use, p_local, hseed)
            write(u, t + after * dt_use, p_local, work, pbuf, hseed, zero)
            # the solve's coupling is the Jacobian at the step's start
            turn(0, t, p_local, hseed)
        last_stage(
            lu,
            ipiv,
            rhs_buf,
            k_stages,
            work,
            dT,
            y,
            p_local,
            t,
            dt_use,
            inv_dt,
            pbuf,
            hseed,
            zero,
        )

    # Or fused (``Rodas5P(fuse_stages=True)``): each stage's right-hand side goes
    # straight into its rows of k, every index a literal, with no buffer between.
    FUSED = meth.fuse_stages and ns == 0

    def make_fused(s):
        d = float(d_row[s])
        row = c_rows[s] or (0.0,)  # stage 0 has no row: its branch is pruned

        @cuda.jit(device=True, experimental_ast_transforms=True)
        def fused(u, t, p_local, k_stages, dT, dt_use, inv_dt, lu, ipiv):
            v = rhs(u, t, p_local)
            for j in consteval(range(n)):
                value = v[j]
                if consteval(d != 0.0):
                    value = value + dt_use * consteval(d) * dT[j]
                if consteval(s > 0):
                    acc = consteval(row[0]) * k_stages[0, j]
                    for r in consteval(range(1, len(row))):
                        acc = acc + consteval(row[r]) * k_stages[r, j]
                    value = value + acc * inv_dt
                k_stages[s, j] = lu_dtype(value)
            solve_local(lu, ipiv, k_stages[s])

        return fused

    fused_stages = [make_fused(s) for s in range(8 if FUSED else 0)]
    # each fused stage, the time it runs at, and the advance after it (the last's
    # stands in for the eighth stage, which has none, and is pruned)
    fused_steps = tuple(
        (g, float(c), advances[min(s, 6)], s < 7, _layer(plan, c), s < 6)
        for s, (g, c) in enumerate(zip(fused_stages, (0.0,) + T_AFTER))
    )

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def fused_steps_run(
        u,
        lu,
        ipiv,
        rhs_buf,
        k_stages,
        work,
        dT,
        y,
        p_local,
        t,
        dt_use,
        inv_dt,
        pbuf,
        hseed,
        zero,
    ):
        for stage, at, advance_to, advances_after, layer, moves in consteval(
            fused_steps
        ):
            if consteval(moves):
                turn(layer, t + at * dt_use, p_local, hseed)
            stage(u, t + at * dt_use, p_local, k_stages, dT, dt_use, inv_dt, lu, ipiv)
            if consteval(advances_after):
                advance_to(u, y, k_stages)

    # None without fusion; its call sits in a branch the compiler prunes
    run_fused: Any = fused_steps_run if FUSED else None

    # Or in a loop (``Rodas5P(stage_loop=True)``): one call site for the right-hand
    # side, while each stage's combinations stay literal, picked by the stage number.
    # A right-hand side of 3500 instructions over five states stalls on
    # instruction fetches when unrolled.
    LOOP = meth.stage_loop
    UNROLL_FUSED = not LOOP and FUSED
    UNROLL = not LOOP and not FUSED
    stage_time = np.asarray((0.0,) + T_AFTER, _precision.REAL_NP)
    one_stage = _select_stage(stages)
    stage_layer = np.asarray(
        [_layer(plan, c) for c in (0.0,) + T_AFTER], dtype=np.int32
    )

    @cuda.jit(device=True)
    def loop_stages(
        u,
        lu,
        ipiv,
        rhs_buf,
        k_stages,
        work,
        dT,
        y,
        p_local,
        t,
        dt_use,
        inv_dt,
        pbuf,
        hseed,
        zero,
    ):
        c_stage = cuda.const.array_like(stage_time)
        layers = cuda.const.array_like(stage_layer)
        for j in range(size):
            u[j] = y[j]
        for s in range(8):
            if s > 0:
                advance(s - 1, u, y, k_stages)
            turn(layers[s], t + c_stage[s] * dt_use, p_local, hseed)
            write(u, t + c_stage[s] * dt_use, p_local, work, pbuf, hseed, zero)
            turn(0, t, p_local, hseed)
            one_stage(
                s,
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )

    @cuda.jit(device=True)
    def step(
        y,
        u,
        work,
        dT,
        k_stages,
        lu,
        ipiv,
        rhs_buf,
        p_local,
        t,
        dt_use,
        pbuf,
        hseed,
        zero,
        jn,
    ):
        inv_dt = 1.0 / dt_use
        dtgamma_inv = inv_dt / GAMMA
        diag = cuda.const.array_like(diag_t)
        jac(y, t, p_local, lu, dT)
        if AUTO:
            jn[0] = jinf(lu)
        sens_dt(y, t, p_local, dT, pbuf, hseed, zero)
        for d_ in range(n):
            lu[diag[d_]] += lu_dtype(dtgamma_inv)
        factorize(lu, ipiv)
        if LOOP:
            loop_stages(
                u,
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )
        if UNROLL_FUSED:
            for j in range(size):
                u[j] = y[j]
            run_fused(
                u,
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )
        if UNROLL:
            for j in range(size):
                u[j] = y[j]
            write(u, t, p_local, work, pbuf, hseed, zero)
            run_stages(
                u,
                lu,
                ipiv,
                rhs_buf,
                k_stages,
                work,
                dT,
                y,
                p_local,
                t,
                dt_use,
                inv_dt,
                pbuf,
                hseed,
                zero,
            )

    return {
        "step": step,
        "write": write,
        "seed": seed,
        "size": size,
        "lu_size": lu_size,
        "ipiv": ipiv_size,
        **explicit,
    }


def _joint_with_pairs(plan: _Plan, rhs, put_rates, tangent, second, third, seed):
    """``(write, sens_dt)`` of a system with second-order columns.

    Pair ``(a, b)``'s column ``h`` has the rate ``D2 f [u_a, u_b] + D f [(h,
    0, ddp)]``, ``u_a = (s_a, 0, dp_a)`` being direction ``a``'s column and
    seed: the derivative of ``s_a``'s rate along direction ``b``. Its
    ``dF/dt`` is the third-order sweep with the time direction fifth.
    """
    n, n1, n2, P_LOCAL = plan.n, plan.n1, plan.n2, plan.p_local
    first_t, second_t = _pair_tables(plan)

    @cuda.jit(device=True)
    def write(z, t, p_local, out, pbuf, hseed, zero):
        put_rates(rhs(z, t, p_local), out, 0)
        tan = cuda.local.array(n, _precision.REAL_T)
        for kk in range(n1):
            base = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent(tan, z, t, p_local, z[base : base + n], 0.0, pbuf)
            for r in range(n):
                out[base + r] = tan[r]
        pa = cuda.local.array(P_LOCAL, _precision.REAL_T)
        pb = cuda.local.array(P_LOCAL, _precision.REAL_T)
        for jj in range(n2):
            a = cuda.const.array_like(first_t)[jj]
            b = cuda.const.array_like(second_t)[jj]
            ca = n + a * n
            cb = n + b * n
            ch = n + (n1 + jj) * n
            seed(a, p_local, pa, hseed)
            seed(b, p_local, pb, hseed)
            seed(n1 + jj, p_local, pbuf, hseed)
            second(
                tan,
                z,
                t,
                p_local,
                z[ca : ca + n],
                0.0,
                pa,
                z[cb : cb + n],
                0.0,
                pb,
                z[ch : ch + n],
                0.0,
                pbuf,
            )
            for r in range(n):
                out[ch + r] = tan[r]

    @cuda.jit(device=True)
    def sens_dt(z, t, p_local, dT, pbuf, hseed, zero):
        column = cuda.local.array(n, _precision.REAL_T)
        for kk in range(n1):
            base = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            second(
                column,
                z,
                t,
                p_local,
                z[base : base + n],
                0.0,
                pbuf,
                zero[0:n],
                1.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
            )
            for r in range(n):
                dT[base + r] = column[r]
        pa = cuda.local.array(P_LOCAL, _precision.REAL_T)
        pb = cuda.local.array(P_LOCAL, _precision.REAL_T)
        for jj in range(n2):
            a = cuda.const.array_like(first_t)[jj]
            b = cuda.const.array_like(second_t)[jj]
            ca = n + a * n
            cb = n + b * n
            ch = n + (n1 + jj) * n
            seed(a, p_local, pa, hseed)
            seed(b, p_local, pb, hseed)
            seed(n1 + jj, p_local, pbuf, hseed)
            third(
                column,
                z,
                t,
                p_local,
                z[ca : ca + n],
                0.0,
                pa,
                z[cb : cb + n],
                0.0,
                pb,
                z[ch : ch + n],
                0.0,
                pbuf,
                zero[0:n],
                1.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
            )
            for r in range(n):
                dT[ch + r] = column[r]

    return write, sens_dt


def _stage_solve_with_pairs(plan: _Plan, second, third, seed, solve_local, lu_dtype):
    """``stage_solve`` of a system with second-order columns.

    The joint iteration matrix stays block lower triangular with the state's
    block on its diagonal: a pair's row couples to the state and to its two
    directions' columns, which are solved before it. The coupling applied to
    their stage increments is one third-order sweep.
    """
    n, n1, n2, P_LOCAL = plan.n, plan.n1, plan.n2, plan.p_local
    first_t, second_t = _pair_tables(plan)

    @cuda.jit(device=True)
    def stage_solve(
        lu, ipiv, rhs_buf, k_stages, s, work, y, p_local, t, pbuf, hseed, zero
    ):
        solve_local(lu, ipiv, rhs_buf)
        for j in range(n):
            k_stages[s, j] = _precision.REAL_NP(rhs_buf[j])
        coupling = cuda.local.array(n, _precision.REAL_T)
        k_state = cuda.local.array(n, _precision.REAL_T)
        for j in range(n):
            k_state[j] = _precision.REAL_NP(k_stages[s, j])
        for kk in range(n1):
            base = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            second(
                coupling,
                y,
                t,
                p_local,
                y[base : base + n],
                0.0,
                pbuf,
                k_state,
                0.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(n):
                rhs_buf[j] = lu_dtype(work[base + j] + coupling[j])
            solve_local(lu, ipiv, rhs_buf)
            for j in range(n):
                k_stages[s, base + j] = _precision.REAL_NP(rhs_buf[j])
        pa = cuda.local.array(P_LOCAL, _precision.REAL_T)
        pb = cuda.local.array(P_LOCAL, _precision.REAL_T)
        ka = cuda.local.array(n, _precision.REAL_T)
        kb = cuda.local.array(n, _precision.REAL_T)
        for jj in range(n2):
            a = cuda.const.array_like(first_t)[jj]
            b = cuda.const.array_like(second_t)[jj]
            ca = n + a * n
            cb = n + b * n
            ch = n + (n1 + jj) * n
            seed(a, p_local, pa, hseed)
            seed(b, p_local, pb, hseed)
            seed(n1 + jj, p_local, pbuf, hseed)
            for j in range(n):
                ka[j] = _precision.REAL_NP(k_stages[s, ca + j])
                kb[j] = _precision.REAL_NP(k_stages[s, cb + j])
            third(
                coupling,
                y,
                t,
                p_local,
                y[ca : ca + n],
                0.0,
                pa,
                y[cb : cb + n],
                0.0,
                pb,
                y[ch : ch + n],
                0.0,
                pbuf,
                k_state,
                0.0,
                zero[0:P_LOCAL],
                ka,
                0.0,
                zero[0:P_LOCAL],
                kb,
                0.0,
                zero[0:P_LOCAL],
                zero[0:n],
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(n):
                rhs_buf[j] = lu_dtype(work[ch + j] + coupling[j])
            solve_local(lu, ipiv, rhs_buf)
            for j in range(n):
                k_stages[s, ch + j] = _precision.REAL_NP(rhs_buf[j])

    return stage_solve


def _block_writer(plan: _Plan) -> MLIRDispatcher:
    """Write the inputs' block for the start of a step, and keep its two ends in ``hseed`` for :func:`_turner`.

    ``hseed`` has a row per direction and one for the values: first the
    block (values, then slopes; the directions' alone), then a layer of
    values at the step's start and one at each of ``plan.times``.
    """
    m, hslot, ns, last = plan.m, plan.hslot, plan.ns, len(plan.times)

    @cuda.jit(device=True)
    def ends(p_local, hseed, t, qa, qa1, qb):
        p_local[hslot] = t
        for j in range(m):
            p_local[hslot + 1 + j] = qa[j]
            p_local[hslot + 1 + m + j] = qa1[j]
            hseed[ns, 2 * m + j] = qa[j]
            hseed[ns, (2 + last) * m + j] = qb[j]
        for kk in range(ns):
            for j in range(m):
                base = m + kk * m + j
                hseed[kk, j] = qa[base]
                hseed[kk, m + j] = qa1[base]
                hseed[kk, 2 * m + j] = qa[base]
                hseed[kk, (2 + last) * m + j] = qb[base]

    return ends


def _turner(plan: _Plan) -> MLIRDispatcher:
    """``turn(layer, at, p_local, hseed)``: put the inputs at stage time ``at`` in their block.

    Layer 0 is the step's start and layer ``k`` the ``k``-th of
    ``plan.times``. The slopes stay the start's: only the derivatives in
    time, taken there, read them.
    """
    m, hslot, ns = plan.m, plan.hslot, plan.ns
    if not m:

        @cuda.jit(device=True)
        def stay(layer, at, p_local, hseed):
            pass

        return stay

    @cuda.jit(device=True)
    def turn(layer, at, p_local, hseed):
        p_local[hslot] = at
        base = (2 + layer) * m
        for j in range(m):
            p_local[hslot + 1 + j] = hseed[ns, base + j]
        for kk in range(ns):
            for j in range(m):
                hseed[kk, j] = hseed[kk, base + j]

    return turn


# --- the kernel ----------------------------------------------------------------------


def _make_run(
    plan: _Plan,
    options,
    meth: _Method,
    fn: dict[str, Any],
    *,
    writes: bool = False,
    waits: bool = False,
):
    """One lane's solve, ``run(i, ...)``: the lane's buffers, the warp's votes, the step and the saves.

    With ``writes`` the lane raises its count of published nodes as it writes
    each, for readers in the same launch, and with ``waits`` it waits for the
    nodes it reads (:func:`_waits`), so one launch can integrate a
    system and its reader side by side.

    One closure serves every system. Each feature is a constant flag, and the
    compiler drops a branch on a constant that is false before it types it, so
    a function the system lacks is ``None`` and never called. A flag is only
    ever tested on its own (``if FLAG:``), which is the form the compiler
    prunes. Where a branch touches the arrays its alternative touches, the two
    are separate ifs and never an if/else, which becomes a select of memref
    descriptors that the LLVM 7 translation rejects.
    """
    n, size, P, N_PARAMS = plan.n, plan.size, plan.p_local, plan.n_params
    MQ, HCOLS = (
        max(1, plan.mq),
        max(1, (len(plan.times) + 3) * plan.m),
    )
    ROWS = plan.ns + 1
    real = _precision.REAL_NP
    WRITES, WAITS = writes, waits
    READS = plan.m > 0  # the system reads inputs from a table
    UPS = max(1, len(plan.system.upstreams))  # the upstreams it reads
    ONE, SEVERAL = READS and UPS == 1, READS and UPS > 1
    HAS_HOOK = plan.system.hook is not None
    HISTORY = bool(options.save_history)
    NO_HISTORY = not HISTORY
    HOOK_READS = HAS_HOOK and READS
    PUBLISH_READS = plan.system.outputs is not None and READS
    READS_AT = HOOK_READS or PUBLISH_READS  # reads the table at times of its own
    IMPLICIT, EXPLICIT, AUTO = meth.implicit, meth.explicit, meth.kind == "auto"
    ZERO, Y_SAVE = max(P, size), size if HAS_HOOK else 1
    N_ERROR = size if options.spec is None else options.spec.n_error
    # each sensitivity column held to its own size, beside the state's error
    SCALED = options.spec is not None and options.spec.error_control == "scaled"
    column_error = column_error_fn(n, size // n)
    lu_t = types.float32 if meth.lu_fp32 else _precision.REAL_T
    LU_SIZE, IPIV_SIZE = fn["lu_size"], fn["ipiv"]
    # a function the system lacks is ``None``, and its call sits in a pruned branch
    absent: Any = None
    wait_for_one, wait_for_nodes = _waits(_can_sleep()) if waits else (absent, absent)
    step, write = fn.get("step", absent), fn["write"]
    tstep, terr = fn.get("tstep", absent), fn.get("terr", absent)
    teig, tdense = fn.get("teig", absent), fn.get("tdense", absent)
    save_hook = fn.get("save_hook", absent)
    table_eval, put_block = fn.get("table_eval", absent), fn.get("block", absent)
    pieces_eval = fn.get("pieces_eval", absent)
    read_stages = fn.get("read_stages", absent)
    publish, tail = fn.get("publish", absent), fn.get("tail", absent)
    publish_at = fn.get("publish_at", absent)
    PUBLISH = plan.system.outputs is not None
    # nodes inside the steps too, at ``grid``'s times
    DENSE = PUBLISH and plan.system.dense_nodes
    # The saves evaluate the states the hook reads and no others. With a history or
    # sensitivity columns they evaluate every state.
    PICKED = (
        HAS_HOOK
        and NO_HISTORY
        and IMPLICIT
        and not EXPLICIT
        and plan.ns == 0
        and bool(plan.system.save_states)
    )
    EVERY = not PICKED
    EXTEND_EVERY = IMPLICIT and EVERY
    terms = R.dense_terms()
    picked_terms, picked_value, picked_start = (
        R.picked_dense(plan.system.save_states, size)
        if PICKED
        else (absent, absent, absent)
    )

    # the controller of each method: its error order, gains and step-ratio bounds
    E1_R, E2_R, E3_R = meth.rodas_gains.exponents(R.ORDER)
    E1_T, E2_T, E3_T = meth.tsit_gains.exponents(T.ORDER)
    PI_R, PID_R = E3_R == 0.0, E3_R != 0.0
    PI_T, PID_T = E3_T == 0.0, E3_T != 0.0
    FMIN_R, FMAX_R, FMIN_T, FMAX_T = (
        R.FACTOR_MIN,
        R.FACTOR_MAX,
        T.FACTOR_MIN,
        T.FACTOR_MAX,
    )
    switch = meth.auto
    STIFF_FIRST = bool(switch.stiff_first) if switch else True
    DTFAC = float(switch.dtfac) if switch else 1.0
    STIFFTOL = float(switch.stifftol) if switch else 0.0
    NONSTIFFTOL = float(switch.nonstifftol) if switch else 0.0
    MAXSTIFF = int(switch.maxstiffstep) if switch else 0
    MAXNONSTIFF = int(switch.maxnonstiffstep) if switch else 0
    STABILITY = TSIT5_STABILITY_SIZE

    @cuda.jit(device=True)
    def run(
        i,
        y0,
        times_all,
        params,
        dt0,
        rtol,
        atol,
        max_steps,
        time_rows,
        weights,
        table,
        rows,
        hist,
        accepted_out,
        rejected_out,
        loop_out,
        hook_out,
        nodes,
        node_count,
        progress,
        grid,
    ):
        # the lanes of this warp that hold a trajectory: every one of them votes below. A
        # block of fewer than 32 threads has fewer lanes, so the vote starts from those.
        lane_mask = cuda.ballot_sync(cuda.activemask(), i < y0.shape[0])  # ty: ignore[unresolved-attribute]
        if i >= y0.shape[0]:
            return
        # one save grid shared by the ensemble, or one row per trajectory
        n_save = times_all.shape[0] // time_rows
        t_row = (i if time_rows > 1 else 0) * n_save
        times = times_all[t_row : t_row + n_save]
        tf = times[n_save - 1]
        dt_init = dt0 if dt0 > 0.0 else (tf - times[0]) * 1e-6
        p_local = cuda.local.array(P, real)
        pbuf = cuda.local.array(P, real)
        zero = cuda.local.array(ZERO, real)
        y_save = cuda.local.array(Y_SAVE, real)
        for c in range(ZERO):
            zero[c] = 0.0
        for c in range(P):
            p_local[c] = 0.0
        for c in range(N_PARAMS):
            p_local[c] = params[i, c]
        hseed = cuda.local.array((ROWS, HCOLS), real)
        for kk in range(ROWS):
            for c in range(HCOLS):
                hseed[kk, c] = 0.0
        if EXPLICIT:
            tk = cuda.local.array((7, size), real)
            tg6 = cuda.local.array(size, real)
            tfb = cuda.local.array(size, real)
            te = cuda.local.array(size, real)
            tok = False  # whether tk[0] holds f(t, y)
        if IMPLICIT:
            lu = cuda.local.array(LU_SIZE, lu_t)
            rhsb = cuda.local.array(n, lu_t)
            ipiv = cuda.local.array(IPIV_SIZE, np.int32)
            k = cuda.local.array((8, size), lu_t)
            jn = cuda.local.array(1, real)
            work = cuda.local.array(size, real)
            dT = cuda.local.array(size, real)
            h3 = cuda.local.array(size, real)
        y = cuda.local.array(size, real)
        u = cuda.local.array(size, real)
        wl = cuda.local.array(size, real)
        for j in range(size):
            y[j] = y0[i, j]
            wl[j] = weights[i, j]
            if HISTORY:
                hist[i, 0, j] = y0[i, j]
        t = times[0]
        save_idx = 1
        n_steps = 0
        accepted = 0
        rejected = 0
        dt = dt_init
        ep1 = 1.0
        ep2 = 1.0
        lep1 = 0.0
        if AUTO:
            # the lane's wish for the next step's method, and the warp's choice
            want = STIFF_FIRST
            mode = STIFF_FIRST
            cnt = 0
            eig = 0.0
        if READS:
            # the inputs: this lane's row of the table, and the piece its time lies in
            qa = cuda.local.array(MQ, real)
            qa1 = cuda.local.array(MQ, real)
            qb = cuda.local.array(MQ, real)
            qb1 = cuda.local.array(MQ, real)
            if ONE:
                # one upstream: its row, the piece the lane's time lies in, the nodes seen
                row = rows[i, 0]
                jq = 0
                seen = 0
                if WAITS:
                    seen = wait_for_one(progress, table, row, t, seen)
                while table[row, jq + 1, 0] < t:
                    jq += 1
                table_eval(table, row, jq, t, qa, qa1)
            if SEVERAL:
                # the same for each upstream, in arrays
                rows_i = rows[i]
                jqs = cuda.local.array(UPS, np.int64)
                jes = cuda.local.array(UPS, np.int64)
                seens = cuda.local.array(UPS, np.int64)
                for uu in range(UPS):
                    jqs[uu] = 0
                    jes[uu] = 0
                    seens[uu] = 0
                if WAITS:
                    wait_for_nodes(progress, table, rows_i, t, seens)
                pieces_eval(table, rows_i, jqs, jqs, t, qa, qa1)
            put_block(p_local, hseed, t, qa, qa1, qa)
        if READS_AT:
            if ONE:
                js = 0
            if SEVERAL:
                jss = cuda.local.array(UPS, np.int64)
                for uu in range(UPS):
                    jss[uu] = 0
            qs = cuda.local.array(MQ, real)
            qs1 = cuda.local.array(MQ, real)
        if HAS_HOOK:
            # Every save slot of the row gets written: the start here, the saves the
            # steps cross, and those past the trajectory's end after the loop. Zeroing
            # the row first stored each lane's thousands of numbers twice, uncoalesced:
            # 7 percent of a batch of 128 CMB solves.
            if EVERY:
                for j in range(size):
                    y_save[j] = y0[i, j]
            if PICKED:
                picked_start(y_save, y0[i])
            save_hook(0, y_save, times[0], p_local, hook_out[i], pbuf, hseed)
        if PUBLISH:
            # the outputs at the start, then after every accepted step; one node stays
            # free for the tail
            fz = cuda.local.array(size, real)
            nc = 0
            full = False
            publish(0, y, t, p_local, nodes[i], pbuf, hseed, zero, fz)
        if DENSE:
            # the next of grid's times to publish, and the state there
            gi = 0
            yg = cuda.local.array(size, real)
            if WRITES:
                cuda.threadfence()  # ty: ignore[unresolved-attribute]
                cuda.atomic.exch(node_count, i, 1)  # ty: ignore[unresolved-attribute]

        # Every lane of the warp stays in the loop until all are done, so that the warp can vote.
        while True:
            running = save_idx < n_save and t < tf and n_steps < max_steps
            if not cuda.any_sync(lane_mask, running):  # ty: ignore[unresolved-attribute]
                break
            if AUTO:
                # The warp's method for the next step: Rodas5P if any lane about to step wants it.
                vote = False
                if cuda.any_sync(lane_mask, running and want):  # ty: ignore[unresolved-attribute]
                    vote = True
                if vote and not mode:
                    dt = dt * DTFAC
                if mode and not vote:
                    dt = dt / DTFAC
                mode = vote
            if not running:
                continue  # this lane is done
            dt_use = dt
            clamped = False
            if dt_use < 1e-30:
                dt_use = 1e-30
            t_end = t + dt_use
            # the last step ends at the end of the solve exactly, where a table ends too
            if t_end >= tf:
                t_end = tf
                dt_use = tf - t
                clamped = True
            if READS:
                # the inputs where the step ends and at its stages, from the table's pieces there.
                # A failed row (its last node is not a number) stops the lane, and
                # everything it has yet to save shows the failure.
                if ONE:
                    if WAITS:
                        seen = wait_for_one(progress, table, row, t_end, seen)
                    je = jq
                    while table[row, je + 1, 0] < t_end:
                        je += 1
                    table_eval(table, row, je, t_end, qb, qb1)
                    if math.isnan(qb[0]):
                        for jj in range(size):
                            y[jj] = qb[0]
                        n_steps = max_steps
                    read_stages(table, row, jq, t, dt_use, hseed)
                if SEVERAL:
                    if WAITS:
                        wait_for_nodes(progress, table, rows_i, t_end, seens)
                    if pieces_eval(table, rows_i, jqs, jes, t_end, qb, qb1):
                        for jj in range(size):
                            y[jj] = math.nan
                        n_steps = max_steps
                    read_stages(table, rows_i, jqs, t, dt_use, hseed)
                put_block(p_local, hseed, t, qa, qa1, qb)

            # which method steps: the system's own, or under Auto the warp's
            rodas = IMPLICIT
            if AUTO:
                rodas = mode
            if IMPLICIT:
                if rodas:
                    step(
                        y,
                        u,
                        work,
                        dT,
                        k,
                        lu,
                        ipiv,
                        rhsb,
                        p_local,
                        t,
                        dt_use,
                        pbuf,
                        hseed,
                        zero,
                        jn,
                    )
                    err_local = 0.0
                    for r in range(size):
                        y_new = u[r] + k[7, r]
                        scale = atol + rtol * max(math.fabs(y[r]), math.fabs(y_new))
                        e = wl[r] * k[7, r] / scale
                        err_local += e * e
                    if SCALED:
                        # work and dT are free until the next step
                        for r in range(size):
                            work[r] = u[r] + k[7, r]
                            dT[r] = k[7, r]
                        err_local = max(
                            err_local, column_error(y, work, dT, wl, atol, rtol)
                        )
                    err_norm = math.sqrt(err_local / N_ERROR)
                    accept = err_norm <= 1.0 and not math.isnan(err_norm)
                    if math.isnan(err_norm) or err_norm > 1e18:
                        own_err = 1e18
                    elif err_norm == 0.0:
                        own_err = 1e-18
                    else:
                        own_err = err_norm
                    lse = math.log(own_err)
                    if PI_R:
                        # err^E1 ep1^E2 as one exp of the logs, the history's log kept from its own step
                        factor = SAFETY * math.exp(E1_R * lse + E2_R * lep1)
                    if PID_R:
                        factor = SAFETY * own_err**E1_R * ep1**E2_R * ep2**E3_R
                    if factor < FMIN_R:
                        factor = FMIN_R
                    elif factor > FMAX_R:
                        factor = FMAX_R
                    dt_new = dt_use * factor
            if EXPLICIT:
                if not rodas:
                    if not tok:
                        write(y, t, p_local, tfb, pbuf, hseed, zero)
                        for j in range(size):
                            tk[0, j] = tfb[j]
                        tok = True
                    tstep(y, u, tg6, tk, tfb, p_local, t, dt_use, pbuf, hseed, zero)
                    terr(tk, dt_use, te)
                    err_local = 0.0
                    for r in range(size):
                        y_new = u[r]
                        scale = atol + rtol * max(math.fabs(y[r]), math.fabs(y_new))
                        e = wl[r] * te[r] / scale
                        err_local += e * e
                    if SCALED:
                        err_local = max(
                            err_local, column_error(y, u, te, wl, atol, rtol)
                        )
                    err_norm = math.sqrt(err_local / N_ERROR)
                    accept = err_norm <= 1.0 and not math.isnan(err_norm)
                    if math.isnan(err_norm) or err_norm > 1e18:
                        own_err = 1e18
                    elif err_norm == 0.0:
                        own_err = 1e-18
                    else:
                        own_err = err_norm
                    lse = math.log(own_err)
                    if PI_T:
                        factor = SAFETY * math.exp(E1_T * lse + E2_T * lep1)
                    if PID_T:
                        factor = SAFETY * own_err**E1_T * ep1**E2_T * ep2**E3_T
                    if factor < FMIN_T:
                        factor = FMIN_T
                    elif factor > FMAX_T:
                        factor = FMAX_T
                    dt_new = dt_use * factor
            if accept:
                ep2 = ep1
                ep1 = own_err
                lep1 = lse
            # a step cut short by the end of the solve does not lower the proposal
            if accept and clamped and dt_new < dt:
                dt_new = dt
            dt = dt_new
            if accept:
                t_old = t
                saves = save_idx < n_save and times[save_idx] <= t_end + 1e-12 * max(
                    1.0, math.fabs(times[save_idx])
                )
                inner = False
                if DENSE:
                    while gi < grid.shape[0] and grid[gi] <= t_old:
                        gi += 1
                    inner = gi < grid.shape[0] and grid[gi] < t_end
                if IMPLICIT:
                    # The continuous extension's three stage combinations, once a step that
                    # saves or publishes inside. work and dT are free until the next step
                    # rewrites them.
                    if rodas and (saves or inner):
                        if EVERY or inner:
                            for jj in range(size):
                                wv, dv, hv = terms(k, jj)
                                work[jj] = wv
                                dT[jj] = dv
                                h3[jj] = hv
                        if PICKED:
                            picked_terms(k, work, dT, h3)
                while save_idx < n_save and times[save_idx] <= t_end + 1e-12 * max(
                    1.0, math.fabs(times[save_idx])
                ):
                    theta = (times[save_idx] - t_old) / dt_use
                    theta1 = 1.0 - theta
                    if PICKED:
                        if rodas:
                            picked_value(theta, y, u, k, work, dT, h3, y_save)
                    if EXTEND_EVERY:
                        if rodas:
                            # the Rosenbrock continuous extension
                            for jj in range(size):
                                y_new = u[jj] + k[7, jj]
                                val = theta1 * y[jj] + theta * (
                                    y_new
                                    + theta1
                                    * (work[jj] + theta * (dT[jj] + theta * h3[jj]))
                                )
                                if HISTORY:
                                    hist[i, save_idx, jj] = val
                                if HAS_HOOK:
                                    y_save[jj] = val
                    if EXPLICIT:
                        if not rodas:
                            # Tsit5's continuous extension
                            tdense(y, tk, dt_use, theta, tfb)
                            for jj in range(size):
                                if HISTORY:
                                    hist[i, save_idx, jj] = tfb[jj]
                                if HAS_HOOK:
                                    y_save[jj] = tfb[jj]
                    if HOOK_READS:
                        # The step's polynomial is what the step integrates against, and inside
                        # a long step it is not the table. A save reads the table's own piece
                        # around its time, as a block that holds those values wherever it is
                        # evaluated. The next step writes its own block before anything reads one.
                        if ONE:
                            if js < jq:
                                js = jq
                            while table[row, js + 1, 0] < times[save_idx]:
                                js += 1
                            table_eval(table, row, js, times[save_idx], qs, qs1)
                        if SEVERAL:
                            for uu in range(UPS):
                                if jss[uu] < jqs[uu]:
                                    jss[uu] = jqs[uu]
                            pieces_eval(
                                table, rows_i, jss, jss, times[save_idx], qs, qs1
                            )
                        put_block(p_local, hseed, times[save_idx], qs, qs1, qs)
                    if HAS_HOOK:
                        save_hook(
                            save_idx,
                            y_save,
                            times[save_idx],
                            p_local,
                            hook_out[i],
                            pbuf,
                            hseed,
                        )
                    save_idx += 1
                if DENSE:
                    # Nodes at grid's times inside the step, from the continuous extension, the
                    # rates its derivative, so no right-hand side runs. Two nodes stay free: the
                    # step's end and the tail. Readers see them with the step's end, whose count
                    # follows the fence after it.
                    while (
                        gi < grid.shape[0]
                        and grid[gi] < t_end
                        and nc + 3 < nodes.shape[1]
                    ):
                        theta = (grid[gi] - t_old) / dt_use
                        theta1 = 1.0 - theta
                        if PUBLISH_READS:
                            # what it publishes inside the step reads the table there
                            if ONE:
                                js = jq
                                while table[row, js + 1, 0] < grid[gi]:
                                    js += 1
                                table_eval(table, row, js, grid[gi], qs, qs1)
                            if SEVERAL:
                                pieces_eval(table, rows_i, jqs, jss, grid[gi], qs, qs1)
                            put_block(p_local, hseed, grid[gi], qs, qs1, qs)
                        if IMPLICIT:
                            if rodas:
                                for jj in range(size):
                                    y_new = u[jj] + k[7, jj]
                                    inside = work[jj] + theta * (
                                        dT[jj] + theta * h3[jj]
                                    )
                                    yg[jj] = theta1 * y[jj] + theta * (
                                        y_new + theta1 * inside
                                    )
                                    slope = dT[jj] + 2.0 * theta * h3[jj]
                                    fz[jj] = (
                                        y_new
                                        - y[jj]
                                        + (theta1 - theta) * inside
                                        + theta * theta1 * slope
                                    ) / dt_use
                        if EXPLICIT:
                            if not rodas:
                                tdense(y, tk, dt_use, theta, tfb)
                                for jj in range(size):
                                    yg[jj] = tfb[jj]
                                write(yg, grid[gi], p_local, fz, pbuf, hseed, zero)
                        nc += 1
                        publish_at(
                            nc,
                            yg,
                            grid[gi],
                            p_local,
                            nodes[i],
                            pbuf,
                            hseed,
                            zero,
                            fz,
                        )
                        gi += 1
                if IMPLICIT:
                    if rodas:
                        if AUTO:
                            eig = jn[0]
                            tok = False
                        for jj in range(size):
                            y[jj] = u[jj] + k[7, jj]
                if EXPLICIT:
                    if not rodas:
                        if AUTO:
                            eig = teig(u, tg6, tk)
                        for jj in range(size):
                            y[jj] = u[jj]
                        for jj in range(size):
                            tk[0, jj] = tk[6, jj]  # first same as last
                t = t_end
                accepted += 1
                if PUBLISH_READS:
                    # the saves and inner nodes left the block at times of their own
                    put_block(p_local, hseed, t, qb, qb1, qb)
                if PUBLISH:
                    if nc + 2 < nodes.shape[1]:
                        nc += 1
                        publish(nc, y, t, p_local, nodes[i], pbuf, hseed, zero, fz)
                        if WRITES:
                            cuda.threadfence()  # ty: ignore[unresolved-attribute]
                            cuda.atomic.exch(node_count, i, nc + 1)  # ty: ignore[unresolved-attribute]
                    else:
                        # out of nodes: the lane stops, and its readers with it
                        full = True
                        n_steps = max_steps
                if READS:
                    # the next step starts where this one ended, in the same piece of the table
                    for j in range(MQ):
                        qa[j] = qb[j]
                        qa1[j] = qb1[j]
                    if ONE:
                        jq = je
                    if SEVERAL:
                        for uu in range(UPS):
                            jqs[uu] = jes[uu]
            else:
                rejected += 1
                if AUTO:
                    # a rejected attempt counts towards the switch too (its estimate is the attempt's own)
                    if mode:
                        eig = jn[0]
                    if not mode:
                        eig = teig(u, tg6, tk)
            if AUTO:
                # Count stiff and non-stiff steps in a row and turn the lane's wish over when a
                # count passes its limit, after every attempt, accepted or not, as
                # OrdinaryDiffEq.jl's ``choose_algorithm!`` runs in each step's footer. Stiff: an
                # explicit step of the next size would leave Tsit5's stability region.
                stiffness = eig * dt / STABILITY
                stol = NONSTIFFTOL
                if mode:
                    stol = STIFFTOL
                if stiffness > stol:
                    if cnt < 0:
                        cnt = 0
                    cnt += 1
                if not (stiffness > stol):
                    if cnt > 0:
                        cnt = 0
                    cnt -= 1
                if cnt > MAXSTIFF:
                    want = True
                if cnt < -MAXNONSTIFF:
                    want = False
            n_steps += 1

        # save times past this trajectory's own end hold its final state
        while save_idx < n_save:
            if EVERY:
                for jj in range(size):
                    if HISTORY:
                        hist[i, save_idx, jj] = y[jj]
                    if HAS_HOOK:
                        y_save[jj] = y[jj]
            if PICKED:
                picked_start(y_save, y)
            if HAS_HOOK:
                save_hook(
                    save_idx, y_save, times[save_idx], p_local, hook_out[i], pbuf, hseed
                )
            save_idx += 1
        if NO_HISTORY:
            for jj in range(size):
                hist[i, 0, jj] = y[jj]
        accepted_out[i] = accepted
        rejected_out[i] = rejected
        loop_out[i] = n_steps
        if PUBLISH:
            tail(nc + 1, nodes[i], times[0], full or t < tf)
            if WRITES:
                # the tail too, which a reader past the last node waits for
                cuda.threadfence()  # ty: ignore[unresolved-attribute]
                cuda.atomic.exch(node_count, i, nc + 2)  # ty: ignore[unresolved-attribute]
            if not WRITES:
                node_count[i] = nc + 1

    return run


_INPUTS = "y0, times_all, params, dt0, rtol, atol, max_steps, time_rows, weights"
_OUTPUTS = "hist, accepted_out, rejected_out, loop_out, hook_out"


def _make_kernel(plan: _Plan, options, meth: _Method, fn: dict[str, Any], tpb: int):
    """The kernel of one system: a lane per trajectory, each running :func:`_make_run`'s ``run``.

    The table and each trajectory's row of it come before the outputs when the
    system reads inputs, and the nodes and their count after them when it
    publishes outputs. A system without either hands ``run`` arrays of the
    same types, which it never touches.
    """
    run = _make_run(plan, options, meth, fn)
    reads, publishes = plan.m > 0, plan.system.outputs is not None
    table = "table, rows" if reads else ""
    published = "nodes, node_count" if publishes else ""
    params = ", ".join(x for x in (_INPUTS, table, _OUTPUTS, published) if x)
    call = (
        f"run(i, {_INPUTS}, {table or 'hist, accepted_out'}, {_OUTPUTS}, "
        f"{published or 'hist, accepted_out'}, accepted_out, times_all)"
    )
    if TARGET == "cpu":
        lines = kernel_lines(params, [("y0.shape[0]", call)])
        return exec_source("kernel", lines, {"run": run, **kernel_names()})
    if TARGET == "hip":
        # the launch sizes its blocks itself, so a lane is its global index
        lines = [f"def kernel({params}):", "    i = cuda.grid(1)", f"    {call}"]
        return exec_source("kernel", lines, {"run": run, "cuda": cuda})
    lines = [
        f"def kernel({params}):",
        f"    i = cuda.blockIdx.x * {int(tpb)} + cuda.threadIdx.x",
        f"    {call}",
    ]
    kernel = exec_source("kernel", lines, {"run": run, "cuda": cuda})
    return kernel


def _build(system: System, n_params: int, options):
    """The plan, the method and the device functions of one system's kernel."""
    plan = plan_system(system, n_params, options.spec, stage_times(options.method))
    # numba's SSA pass recurses once per basic block, and this kernel has many.
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    meth = resolve_method(plan, options)
    fn: dict[str, Any] = dict(_step_functions(plan, meth))
    fn["save_hook"] = _make_hook(plan, fn["seed"])
    writers = _make_publisher(plan, fn["write"], fn["seed"])
    fn["publish"], fn["publish_at"] = (None, None) if writers is None else writers
    if fn["publish"] is not None:
        fn["tail"] = tail_fn(int(system.n_outputs), 1 + plan.ns)
    if plan.m:
        if len(plan.system.upstreams) > 1:
            fn["pieces_eval"] = table_eval_fn(plan.system.upstreams, plan.ns)
        else:
            fn["table_eval"] = one_table_eval_fn(plan.m, plan.ns)
        fn["block"] = _block_writer(plan)
        fn["read_stages"] = stage_reader(plan)
    return plan, meth, fn


def _jit_kernel(kernel, options):
    if TARGET == "cpu":
        return jit_kernel(kernel)
    if TARGET == "hip":
        # numba.hip takes no register cap, and its own cache keys on the
        # closure numba pickles, which never matches twice (modax._kernel_cache)
        return cuda.jit(kernel)
    from modax._kernel_cache import enable_content_cache

    jit_options: dict[str, Any] = (
        {}
        if options.max_registers is None
        else {"max_registers": options.max_registers}
    )
    compiled = cuda.jit(**jit_options)(kernel)
    if options.cache:
        enable_content_cache(compiled)
    return compiled


@functools.cache
def make_generated_kernel(system: System, n_params: int, options):
    """The kernel of one system, one trajectory per thread.

    ``options`` is the :class:`~modax._options.KernelOptions`. Returns
    ``(kernel, trajectories_per_block)``. The kernel takes the standard
    argument list, with the table and each trajectory's row of it before the
    outputs when the system reads inputs.
    """
    plan, meth, fn = _build(system, n_params, options)
    tpb = int(options.trajectories_per_block)
    return _jit_kernel(_make_kernel(plan, options, meth, fn, tpb), options), tpb


@functools.cache
def make_graph_kernel(systems: tuple, n_params: tuple, options: tuple):
    """One kernel that integrates every block of a graph side by side.

    ``systems``, ``n_params`` and ``options`` hold one entry per block, in an
    order where every block comes after the blocks it reads. Each block's
    lanes take the next CUDA blocks of the launch, so every lane a reader
    waits on is resident before it waits. A block with readers publishes its
    nodes into one shared table as it accepts steps, at its own rows of it,
    and raises a count per row after each; a reader waits on those counts
    for the nodes it reads. The kernel takes the scalars, the zeros the
    counts start from, each block's inputs (``y0``, save times, parameters,
    error weights, time rows, a reader's rows of the table and the node
    times of a block with dense nodes), the table and its counts, then each
    block's outputs. The last block's options
    supply the register cap. The kernel reads its block size from the launch,
    so one kernel serves every size.

    The CPU and HIP targets run the blocks one after another instead, each
    after those it reads: the CPU kernel loops over them, and the HIP kernel
    takes a leading ``stage`` and runs that block's lanes, one launch a
    block.
    """
    runs: dict[str, Any] = {"cuda": cuda}
    header = ["dt0", "rtol", "atol", "max_steps", "zeros"]
    outputs = ["nodes", "count"]
    # every block's first CUDA block and first row of the table, then one branch each,
    # as separate ifs: an if/elif chain over three runs came out as bitcode libNVVM's
    # LLVM 7 reader rejects ("Inserted value type doesn't match aggregate type")
    bounds = [
        "    b = cuda.blockIdx.x",
        "    tpb = cuda.blockDim.x",
        "    start_0 = 0",
        "    row_0 = 0",
    ]
    branches: list[str] = []
    # the CPU's form: each block's row of the table, then a loop over its lanes
    table_rows = ["    row_0 = 0"]
    loops: list[tuple[str, str]] = []
    for k, (system, n, opts) in enumerate(zip(systems, n_params, options)):
        plan, meth, fn = _build(system, n, opts)
        reads, publishes = plan.m > 0, system.outputs is not None
        runs[f"run_{k}"] = _make_run(
            plan, opts, meth, fn, writes=publishes, waits=reads
        )
        header += [f"y0_{k}", f"t_{k}", f"p_{k}", f"w_{k}", f"trows_{k}"]
        if reads:
            header.append(f"rows_{k}")
        if system.dense_nodes:
            header.append(f"g_{k}")
        outs = [f"hist_{k}", f"acc_{k}", f"rej_{k}", f"loop_{k}", f"hook_{k}"]
        outputs += outs
        bounds += [
            f"    start_{k + 1} = start_{k} + (y0_{k}.shape[0] + tpb - 1) // tpb",
            f"    row_{k + 1} = row_{k}" + (f" + y0_{k}.shape[0]" if publishes else ""),
        ]
        table = f"nodes, rows_{k}" if reads else f"hist_{k}, acc_{k}"
        written = (
            f"nodes[row_{k}:], count[row_{k}:]" if publishes else f"hist_{k}, acc_{k}"
        )
        progress = "count" if reads else f"acc_{k}"
        arguments = (
            f"y0_{k}, t_{k}, p_{k}, dt0, rtol, atol, max_steps, trows_{k}, w_{k}, "
            f"{table}, {', '.join(outs)}, {written}, {progress}, "
            f"{f'g_{k}' if system.dense_nodes else f't_{k}'}"
        )
        branches += [
            f"    if b >= start_{k} and b < start_{k + 1}:",
            f"        run_{k}((b - start_{k}) * tpb + cuda.threadIdx.x, {arguments})",
        ]
        table_rows.append(bounds[-1])
        loops.append((f"y0_{k}.shape[0]", f"run_{k}(i, {arguments})"))
    if TARGET == "cpu":
        first, *loop_lines = kernel_lines(", ".join(header + outputs), loops)
        lines = [first, *table_rows, *loop_lines]
        runs.update(kernel_names())
    elif TARGET == "hip":
        # one launch per block, ``stage`` naming the block whose lanes run
        lines = [
            f"def kernel({', '.join(['stage'] + header + outputs)}):",
            "    i = cuda.grid(1)",
            *table_rows,
        ]
        for k, (_, call) in enumerate(loops):
            lines += [f"    if stage == {k}:", f"        {call}"]
    else:
        lines = [f"def kernel({', '.join(header + outputs)}):", *bounds, *branches]
    kernel = exec_source("kernel", lines, runs)
    return _jit_kernel(kernel, options[-1])


@functools.cache
def state_outputs(n: int, reads: bool) -> Callable[..., tuple[float, ...]]:
    """``(y, t, p[, u]) -> y`` as a tuple: a block's outputs when it has no save hook."""
    # plain functions, as a callback is: the solve compiles and differentiates them
    if reads:

        def state_of_reader(y, t, p, u):
            out = ()
            for j in consteval(range(n)):
                out = out + (y[j],)
            return out

        return state_of_reader

    def state(y, t, p):
        out = ()
        for j in consteval(range(n)):
            out = out + (y[j],)
        return out

    return state
