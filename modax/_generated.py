"""The generated kernel: one system, stepped by Rodas5P, Tsit5 or a switch between them.

:func:`make_generated_kernel` writes a kernel's source for one
:class:`System` and compiles it. :func:`modax.solve` uses it for what the two
hand-written kernels (:mod:`modax._rodas5P`, :mod:`modax._tsit5`) do not do:

* **Auto.** The warp, not the lane, picks each step's method: Rodas5P when
  any lane about to step wants it, on a stiffness estimate.
* **Regimes.** Approximations that hold some states still. The warp takes
  the approximations all of its lanes are in, and the right-hand side, the
  Jacobian sweeps, the factorisation and the solves skip the settled states.
* **Inputs.** Functions of time that the right-hand side reads, given as a
  table (:class:`modax.Table`): a trajectory another solve computed once for
  many of this one's. Before a step over ``[t, t + h]`` a lane evaluates the
  table's piecewise cubic at ``t + h``: the value and the slope of every
  input. With the same two numbers at ``t`` it writes four Hermite
  coefficients per input into its local parameter row, and its generated
  right-hand side evaluates the cubic through them. The step sees each
  input as one polynomial in ``t``, whatever the number of table nodes it
  spans, and the Enzyme sweeps differentiate it with the rest. A save reads
  the table's own piece, since inside a long step that polynomial is not
  the table.

Forward sensitivities. The lane carries a column per direction. Each
direction's parameter seed is its window of the parameter row plus the
Hermite coefficients of the inputs' tangents, which the table holds beside
the values, so ``df/du du/dtheta`` comes out of the same forward sweep as
``J S + J_p``.
"""

from __future__ import annotations

import functools
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np
from numba_cuda_mlir import cuda, types
from numba_cuda_mlir.descriptor import MLIRDispatcher

from modax import _precision
from modax import _rodas4PW as R4
from modax import _tsit5 as T
from modax._codegen import compile_device_source
from modax._kernel_cache import enable_content_cache
from modax._methods import (
    TSIT5_STABILITY_SIZE,
    Auto,
    Ordering,
    Rodas4PW,
    method_parts,
    option_or,
)
from modax._numba_common import SAFETY, PIDGains, as_cuda_device
from modax._sensitivity import (
    SensitivitySpec,
    make_quantity_second_tangent,
    make_quantity_tangent,
    make_second_tangent,
    make_tangent,
    own_params,
)
from modax._sparse_direct import masked_solver_for, sparse_direct_solver_for
from modax._sparsity import (
    Pattern,
    colour_sparsity,
    dense_jacobian,
)

# --- the user's description -----------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Regimes:
    """Approximations a system's trajectories pass through, each holding some states still.

    Approximation ``b`` is on for a trajectory when bit ``b`` of its regime
    word is set. The right-hand side then returns zero for the
    states ``masked[b]`` and reads none of them elsewhere. Every step, each
    lane reports its word (``wish``) and the warp takes the bits all of its
    lanes about to step have set. The kernel writes that word to column
    ``column`` of the parameter row, where the right-hand side reads it and
    skips the work of the settled states, and the factorisation and the
    triangular solves leave their rows and columns out. With no bit set the
    step is the full one, so a lane's own approximations must not depend
    on the warp's word, only what it skips.

    **States that leave the matrix.** A bit may also name ``explicit``
    states: while it is set they keep moving, but their rows and columns
    leave the iteration matrix, whose sweeps, factorisation and solves then
    cover the other states alone. A stage of such a state is solved against
    ``I / (h gamma)``, as an explicit method would. This is for the part of
    a system that is not stiff over some stretch of the solve (an additive
    splitting chosen at run time). The step stays of order 4 with
    :class:`~modax.Rodas4PW`, a W-method. Rodas5P meets the W conditions to
    second order only and pays with smaller steps.

    A lane sets such a bit through ``wish`` like any other. With ``detect``
    the kernel also judges it, by the stiffness test of
    :class:`~modax.Auto` on those states alone: while they are in the
    matrix, the largest absolute row sum of their rows of the Jacobian, and
    while they are out, the largest ``|f_j(u_b) - f_j(u_a)| / |u_b,j -
    u_a,j|`` among them for the arguments of the step's last two stages,
    which share the time ``t + h``. The estimate times the next step size,
    over the reach of the explicit stages on the negative real axis, counts
    as stiff above ``stifftol`` (``nonstifftol`` while the states are out).
    After more than ``maxstiffstep`` stiff attempts in a row the lane clears
    the bit, after more than ``maxnonstiffstep`` others it allows it again,
    and the bit of the word is ``wish``'s and the kernel's together.
    ``nonstifftol`` is well below one: the error control of the explicit
    stages holds the step under their stability bound, at a third of it or
    so, and a step that close is limited by the states that are out.

    Regimes take Rodas5P or Rodas4PW and a sparsity pattern. A
    differentiated solve takes every step in full.

    Args:
        column: The parameter column the kernel writes the warp's word to.
        wish: ``wish(y, t, p[, u]) -> float``, the lane's regime word. A bit
            it sets must hold over the step that starts at ``t``.
        masked: Per bit, the indices of the states that hold still.
        explicit: Per bit, the indices of the states that leave the matrix.
        detect: Per bit, whether the kernel's stiffness test must agree.
    """

    column: int
    wish: Callable[..., float]
    masked: tuple[tuple[int, ...], ...]
    # The words a warp may take, 0 among them: the kernel compiles a
    # factorisation, solves and stage sums for each, so name only the
    # combinations that occur. ``None`` allows every combination. A warp
    # whose lanes agree on a word outside the list takes the listed word
    # with the most of its bits.
    words: tuple[int, ...] | None = None
    explicit: tuple[tuple[int, ...], ...] | None = None
    detect: tuple[bool, ...] | None = None
    stifftol: float = 0.9
    nonstifftol: float = 0.3
    maxstiffstep: int = 10
    maxnonstiffstep: int = 3

    def __post_init__(self) -> None:
        masked = tuple(tuple(int(i) for i in bit) for bit in self.masked)
        if not 1 <= len(masked) <= 4:
            raise ValueError("regimes take one to four approximations")
        object.__setattr__(self, "masked", masked)
        explicit = tuple(
            tuple(int(i) for i in bit) for bit in (self.explicit or ((),) * len(masked))
        )
        detect = tuple(bool(d) for d in (self.detect or (False,) * len(masked)))
        if len(explicit) != len(masked) or len(detect) != len(masked):
            raise ValueError("explicit and detect have one entry per approximation")
        for bit, (still, out, judged) in enumerate(zip(masked, explicit, detect)):
            if set(still) & set(out):
                raise ValueError(
                    f"bit {bit} both holds a state still and steps it explicitly"
                )
            if judged and not out:
                raise ValueError(
                    f"bit {bit} has no explicit states for the kernel to judge"
                )
        object.__setattr__(self, "explicit", explicit)
        object.__setattr__(self, "detect", detect)
        words = (
            tuple(range(1 << len(masked)))
            if self.words is None
            else tuple(sorted({int(x) for x in self.words} | {0}))
        )
        if words[-1] >= 1 << len(masked):
            raise ValueError("a regime word sets a bit no approximation has")
        object.__setattr__(self, "words", words)

    @property
    def masks(self) -> tuple[frozenset[int], ...]:
        """The settled states of every allowed word, in the order of ``words``."""
        assert self.words is not None
        return tuple(
            frozenset(
                i for b, bit in enumerate(self.masked) if word >> b & 1 for i in bit
            )
            for word in self.words
        )

    @property
    def explicit_sets(self) -> tuple[frozenset[int], ...]:
        """The states out of the matrix but moving under every allowed word, in the order of ``words``."""
        assert self.words is not None and self.explicit is not None
        return tuple(
            frozenset(
                i for b, bit in enumerate(self.explicit) if word >> b & 1 for i in bit
            )
            for word in self.words
        )

    @property
    def outside(self) -> tuple[frozenset[int], ...]:
        """The states the iteration matrix leaves out under every allowed word: settled or explicit."""
        return tuple(a | b for a, b in zip(self.masks, self.explicit_sets))

    @property
    def variant(self) -> tuple[int, ...]:
        """For every raw word, the index in ``words`` of the variant a warp takes."""
        assert self.words is not None
        out = []
        for raw in range(1 << len(self.masked)):
            subsets = [i for i, word in enumerate(self.words) if word & ~raw == 0]
            out.append(max(subsets, key=lambda i: bin(self.words[i]).count("1")))  # ty: ignore[not-subscriptable]
        return tuple(out)


@dataclass(frozen=True, eq=False)
class System:
    """What the generated kernel integrates.

    Args:
        rhs: ``rhs(y, t, p) -> tuple`` of the ``n`` rates, or
            ``rhs(y, t, p, u)`` with inputs, ``u`` the tuple of their values.
        n: The number of states.
        n_inputs: How many inputs the callbacks read, 0 without a table.
        sparsity: The Jacobian's pattern, dense when ``None``.
        regimes: The approximations its trajectories pass through.
        hook: ``hook(y, t, p[, u]) -> tuple`` of ``n_hook`` quantities to
            keep at every save.
        n_hook: The length of the tuple ``hook`` returns.
        tabulated: ``tabulated(y, t, p) -> tuple`` of ``n_tabulated``
            quantities to keep at the solve's own steps, as the nodes of a
            table. A system keeps a hook's quantities or a table's.
        n_tabulated: The length of the tuple ``tabulated`` returns.
    """

    rhs: Callable[..., tuple[float, ...]]
    n: int
    n_inputs: int = 0
    sparsity: Pattern | None = None
    regimes: Regimes | None = None
    hook: Callable[..., tuple[float, ...]] | None = None
    n_hook: int = 0
    tabulated: Callable[..., tuple[float, ...]] | None = None
    n_tabulated: int = 0
    name: str = "the system"


@dataclass(frozen=True, eq=False)
class _Inputs:
    """The table of inputs, in the plan's place of something the system reads."""

    n_quantities: int
    n: int = 0
    name: str = "the inputs"


# --- the plan: layout and bookkeeping ---------------------------------------------------

CUBIC_LINES = [
    "    s2 = s * s",
    "    s3 = s2 * s",
    "    b0 = 1.0 - 3.0 * s2 + 2.0 * s3",
    "    b1 = s - 2.0 * s2 + s3",
    "    b2 = 3.0 * s2 - 2.0 * s3",
    "    b3 = s3 - s2",
]


@dataclass(frozen=True)
class _BlockPlan:
    """Everything the kernel builder knows about one block."""

    b: int
    block: Any
    idx: tuple[int, ...]  # the user's indices of its states
    reads: tuple[int, ...]
    readers: tuple[int, ...]
    dirs: tuple[int, ...]  # the user's direction indices it carries
    pos: tuple[int, ...]  # user direction -> its own, or -1
    hslot: int  # where its Hermite block starts in the local parameter row, -1 if nothing reads it
    pattern: Pattern | None

    @property
    def n(self) -> int:
        return self.block.n

    @property
    def m(self) -> int:
        """Quantities it publishes (0 when nothing reads it)."""
        return self.block.n_quantities if self.readers else 0

    @property
    def ns(self) -> int:
        return len(self.dirs)

    @property
    def size(self) -> int:
        return self.n * (1 + self.ns)

    @property
    def mq(self) -> int:
        return self.m * (1 + self.ns)

    @property
    def sink(self) -> bool:
        return not self.readers


@dataclass(frozen=True)
class _Plan:
    blocks: tuple[_BlockPlan, ...]
    n_vars: int
    n_params: int
    p_local: int  # the local parameter row's length
    n_sens: int
    dir_param_col: tuple[int, ...]  # where each direction's dp starts in the row
    n_dp: int  # the parameters a direction moves, 0 without directions

    def hoff(self, b: int, w: int) -> int:
        """Where upstream ``w``'s coefficients start in reader ``b``'s hseed rows."""
        off = 0
        for u in self.blocks[b].reads:
            if u == w:
                return off
            off += 4 * self.blocks[u].m
        raise KeyError(w)

    def hcols(self, b: int) -> int:
        return sum(4 * self.blocks[u].m for u in self.blocks[b].reads)


class _Tableau(NamedTuple):
    """A Rosenbrock method as the generated step reads it.

    Stage ``s`` solves ``(I / (h gamma) - J) k_s = f(u_s) + h d_s f_t + sum_j
    c[s][j] k_j / h``. Its argument is ``u_s = y + sum_j a[s - 1][j] k_j``
    for the first ``len(a)`` stages after stage 0 and ``u_{s-1} + k_{s-1}``
    after them, evaluated at ``t + after[s - 1] h``. The step ends at the
    last stage's argument plus its increment, which is also the error
    estimate, and ``h1, h2, h3`` weight the stages into the continuous
    extension ``(1 - theta) y + theta (y_new + (1 - theta) (h1 + theta (h2 +
    theta h3)))``.
    """

    gamma: float
    c: tuple[tuple[float, ...], ...]
    d: tuple[float, ...]
    a: tuple[tuple[float, ...], ...]
    after: tuple[float, ...]
    extension: tuple[tuple[float, ...], ...]
    order: int
    factor_min: float
    factor_max: float
    reach: float  # how far the stages with an empty matrix are stable on the negative real axis

    @property
    def stages(self) -> int:
        return len(self.d)


def _rows(coeff_rows):
    return tuple(tuple(float(c) for c in row) for row in coeff_rows)


@functools.cache
def tableau_of(name: str) -> _Tableau:
    """The tableau ``"rodas5p"`` or ``"rodas4pw"``."""
    from modax import _rodas5P as R

    if name == "rodas4pw":
        return _Tableau(
            gamma=R4.GAMMA,
            c=_rows(R4.C_ROWS),
            d=tuple(float(x) for x in R4.D_ROW),
            a=_rows(R4.A_ROWS[1:8]),
            after=tuple(float(x) for x in R4.C_NODES[1:]),
            extension=_rows((*R4.H_ROWS, (0.0,) * R4.N_STAGES)),
            order=R4.ORDER,
            factor_min=R4.FACTOR_MIN,
            factor_max=R4.FACTOR_MAX,
            reach=R4.JACOBIAN_FREE_REAL_STABILITY,
        )
    return _Tableau(
        gamma=R.GAMMA,
        c=_rows(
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
        ),
        d=(R.D1, R.D2, R.D3, R.D4, R.D5, 0.0, 0.0, 0.0),
        a=_rows(
            (
                (R.A21,),
                (R.A31, R.A32),
                (R.A41, R.A42, R.A43),
                (R.A51, R.A52, R.A53, R.A54),
                (R.A61, R.A62, R.A63, R.A64, R.A65),
            )
        ),
        after=(R.C2, R.C3, R.C4, R.C5, 1.0, 1.0, 1.0),
        extension=(
            (
                25.948786856663858,
                -2.5579724845846235,
                10.433815404888879,
                -2.3679251022685204,
                0.524948541321073,
                1.1241088310450404,
                0.4272876194431874,
                -0.17202221070155493,
            ),
            (
                -9.91568850695171,
                -0.9689944594115154,
                3.0438037242978453,
                -24.495224566215796,
                20.176138334709044,
                15.98066361424651,
                -6.789040303419874,
                -6.710236069923372,
            ),
            (
                11.419903575922262,
                2.8879645146136994,
                72.92137995996029,
                80.12511834622643,
                -52.072871366152654,
                -59.78993625266729,
                -0.15582684282751913,
                4.883087185713722,
            ),
        ),
        order=R.ORDER,
        factor_min=R.FACTOR_MIN,
        factor_max=R.FACTOR_MAX,
        # Rodas5P with an empty matrix is an explicit method of order 2
        reach=2.0,
    )


@dataclass(frozen=True)
class _Method:
    """A block's method resolved against the solve: which steps it takes, with what options."""

    kind: str  # "rodas", "tsit5" or "auto"
    lu_fp32: bool  # the Rodas5P factorisation in single precision
    rodas_gains: PIDGains
    tsit_gains: PIDGains
    auto: Auto | None = None
    ordering: Ordering = "amd"  # the sparse LU's fill-reducing permutation
    tableau_name: str = "rodas5p"  # the implicit steps' method

    @property
    def tableau(self) -> _Tableau:
        return tableau_of(self.tableau_name)

    @property
    def implicit(self) -> bool:
        return self.kind in ("rodas", "auto")

    @property
    def explicit(self) -> bool:
        return self.kind in ("tsit5", "auto")

    @property
    def switch(self) -> Auto:
        """The ``Auto`` options of a switching block."""
        assert self.auto is not None, "only an Auto block switches"
        return self.auto


def resolve_method(bp: _BlockPlan, options) -> _Method:
    """The solve's method with its options: which steps the system takes."""
    method = options.method
    rodas, tsit = method_parts(method)
    kind = (
        "auto"
        if isinstance(method, Auto)
        else ("rodas" if rodas is not None else "tsit5")
    )
    if kind != "rodas" and bp.ns > 0:
        raise NotImplementedError(
            f"forward sensitivities through an explicit ({type(method).__name__}) step are not implemented"
        )
    if isinstance(rodas, Rodas4PW) and bp.ns > 0:
        raise NotImplementedError(
            "forward sensitivities through a Rodas4PW step are not implemented"
        )
    return _Method(
        kind=kind,
        lu_fp32=options.lu_precision == "fp32",
        rodas_gains=option_or(rodas, "gains", options.gains),
        tsit_gains=option_or(tsit, "gains", options.gains),
        auto=method if isinstance(method, Auto) else None,
        ordering=option_or(rodas, "ordering", options.ordering),
        tableau_name="rodas4pw" if isinstance(rodas, Rodas4PW) else "rodas5p",
    )


def _table(seq) -> np.ndarray:
    """``seq`` as an int32 index table, ``(-1,)`` when empty."""
    return np.asarray(seq or (-1,), dtype=np.int32)


def hermite_slot(hslot: int, j: int) -> int:
    """First of the four Hermite coefficients of quantity ``j`` in the Hermite block at ``hslot``."""
    return hslot + 2 + 4 * j


def plan_system(system: System, n_params: int, spec: SensitivitySpec | None) -> _Plan:
    """Lay the system out: its directions and, with inputs, their Hermite slots.

    The local parameter row is the launch's row followed by the inputs'
    Hermite block: the step's start, its length and four coefficients per
    input. Every direction moves the whole initial state, the parameters and
    the inputs.
    """
    n_sens = spec.n_sens if spec is not None else 0
    if spec is not None:
        own_params(n_params, spec)  # the row holds the parameters and directions
    dir_param_col = (
        tuple(spec.direction_offset(k) for k in range(n_sens)) if spec else ()
    )
    n_dp = spec.n_params if spec is not None else 0
    dirs = tuple(range(n_sens))
    blocks: list[_BlockPlan] = []
    p_local = n_params
    if system.n_inputs:
        blocks.append(
            _BlockPlan(
                b=0,
                block=_Inputs(system.n_inputs),
                idx=(),
                reads=(),
                readers=(1,),
                dirs=dirs,
                pos=dirs,
                hslot=n_params,
                pattern=None,
            )
        )
        p_local += 2 + 4 * system.n_inputs
    blocks.append(
        _BlockPlan(
            b=len(blocks),
            block=system,
            idx=tuple(range(system.n)),
            reads=tuple(range(len(blocks))),
            readers=(),
            dirs=dirs,
            pos=dirs,
            hslot=-1,
            pattern=system.sparsity,
        )
    )
    return _Plan(
        tuple(blocks), system.n, n_params, p_local, n_sens, dir_param_col, n_dp
    )


# --- generated wrappers: the upstream quantities as polynomials of t ------------------


def cubic_read_lines(hslot: int, names: list[str], suffix: str) -> list[str]:
    """Lines evaluating the quantities of the Hermite block at ``hslot`` of ``p`` into ``names``."""
    hh = f"hh{suffix}"
    lines = [
        f"    {hh} = p[{hslot + 1}]",
        f"    s = (t - p[{hslot}]) / {hh}",
        *CUBIC_LINES,
    ]
    for j, name in enumerate(names):
        c = hermite_slot(hslot, j)
        lines.append(
            f"    {name} = b0 * p[{c}] + {hh} * b1 * p[{c + 1}]"
            f" + b2 * p[{c + 2}] + {hh} * b3 * p[{c + 3}]"
        )
    return lines


def _cubic_reads(plan: _Plan, bp: _BlockPlan) -> tuple[list[str], str]:
    """Lines evaluating every upstream quantity from ``p``, and the tuple expression ``q``."""
    lines: list[str] = []
    names: list[str] = []
    for u in bp.reads:
        up = plan.blocks[u]
        values = [f"q_{u}_{j}" for j in range(up.m)]
        lines += cubic_read_lines(up.hslot, values, f"_{u}")
        names += values
    return lines, "(" + ", ".join(names) + ",)"


def _wrap(
    plan: _Plan, bp: _BlockPlan, name: str, user: str, fn, width: int
) -> MLIRDispatcher:
    """``{name}_b(y, t, p)``: ``fn`` with the block's upstream read from ``p``."""
    reads, q = _cubic_reads(plan, bp)
    lines = [
        f"def {name}_{bp.b}(y, t, p):",
        *reads,
        f"    q = {q}",
        f"    return {user}(y, t, p, q)",
    ]
    # numba-cuda-mlir cannot return a one-tuple from a called device function
    return compile_device_source(
        f"{name}_{bp.b}",
        lines,
        {user: as_cuda_device(fn)},
        inline="never" if width > 1 else "always",
    )


def _wrap_rhs(plan: _Plan, bp: _BlockPlan) -> MLIRDispatcher:
    """``rhs_b(y, t, p)``: the block's right-hand side with its upstream read from ``p``."""
    if not bp.reads:
        return as_cuda_device(bp.block.rhs)
    return _wrap(plan, bp, "rhs", "user_rhs", bp.block.rhs, bp.n)


# --- shared device functions ------------------------------------------------------


@functools.cache
def table_eval_fn(m: int, ns: int) -> MLIRDispatcher:
    """The inputs at ``t`` from the table's piece between nodes ``j`` and ``j + 1`` of ``row``.

    A node holds, for the values and then for every direction's tangents,
    a time (the values' alone is read), ``m`` values and ``m`` slopes. The
    piece is the cubic Hermite interpolant of the two nodes. This writes its
    value and slope at ``t``, the values' first and then each direction's,
    ``m`` apiece.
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


def _make_hook(plan: _Plan, bp: _BlockPlan, seed) -> MLIRDispatcher | None:
    """The kernel's save hook: the system's quantities at a save, then their tangents.

    It stores ``n_hook * (1 + n_sens)`` numbers per save: the values, then
    for every direction ``dq = (dq/dy) S + (dq/dp) dp + (dq/du) du``, one
    forward sweep seeded as the right-hand side's are.
    """
    system = bp.block
    if system.hook is None:
        return None
    n, ns, n_out, P_LOCAL = bp.n, bp.ns, int(system.n_hook), plan.p_local
    fn = (
        _wrap(plan, bp, "hook", "user_hook", system.hook, n_out)
        if bp.reads
        else as_cuda_device(system.hook)
    )
    width = n_out * (1 + ns)
    if ns == 0:

        @cuda.jit(device=True)
        def save_hook(save_idx, y, t, p_local, acc, pbuf, hseed):
            values = fn(y, t, p_local)
            base = n_out * save_idx
            for j in range(n_out):
                acc[base + j] = values[j]

        return save_hook

    tangent_of = make_quantity_tangent(fn, n_out, n, P_LOCAL)

    @cuda.jit(device=True)
    def save_hook_and_tangents(save_idx, y, t, p_local, acc, pbuf, hseed):
        values = fn(y[0:n], t, p_local)
        base = width * save_idx
        for j in range(n_out):
            acc[base + j] = values[j]
        tan = cuda.local.array(n_out, _precision.REAL_T)
        for kk in range(ns):
            column = n + kk * n
            seed(kk, p_local, pbuf, hseed)
            tangent_of(tan, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            out = base + n_out * (1 + kk)
            for j in range(n_out):
                acc[out + j] = tan[j]

    return save_hook_and_tangents


# --- per-block device functions ------------------------------------------------------


def _make_node_hook(plan: _Plan, bp: _BlockPlan) -> MLIRDispatcher:
    """The hook of a tabulating system: a node's time, quantities and their time derivatives.

    The derivative along the trajectory is ``D q[(f, 1, 0)]``, one forward
    sweep of the quantities seeded with the rates. With directions every
    direction's tangents follow: ``dq = D q[(S, 0, dp)]`` and its rate ``D2
    q[(S, 0, dp), (f, 1, 0)] + D q[(S', 0, 0)]`` with ``S' = D f[(S, 0,
    dp)]``, forward over forward. The time's tangent is zero. A node takes
    ``(1 + 2 m) (1 + n_sens)`` numbers.
    """
    system = bp.block
    n, ns, m, P_LOCAL = bp.n, bp.ns, int(system.n_tabulated), plan.p_local
    n_dp = plan.n_dp
    rhs, outputs = as_cuda_device(system.rhs), as_cuda_device(system.tabulated)
    out_tangent = make_quantity_tangent(outputs, m, n, P_LOCAL)
    width = 1 + 2 * m
    real = _precision.REAL_T
    dpc_t = _table(plan.dir_param_col)

    if ns == 0:

        @cuda.jit(device=True)
        def node_values(index, y, t, p_local, acc, pbuf, zero):
            g = cuda.local.array(n, real)
            q1 = cuda.local.array(m, real)
            rates = rhs(y, t, p_local)
            for j in range(n):
                g[j] = rates[j]
            q = outputs(y, t, p_local)
            out_tangent(q1, y, t, p_local, g, 1.0, zero[0:P_LOCAL])
            base = width * index
            acc[base] = t
            for j in range(m):
                acc[base + 1 + j] = q[j]
                acc[base + 1 + m + j] = q1[j]

        return node_values

    tangent = make_tangent(system.rhs, n, P_LOCAL)
    out_second = make_quantity_second_tangent(outputs, m, n, P_LOCAL)

    @cuda.jit(device=True)
    def node_values_and_tangents(index, y, t, p_local, acc, pbuf, zero):
        g = cuda.local.array(n, real)
        sp = cuda.local.array(n, real)
        q1 = cuda.local.array(m, real)
        rates = rhs(y[0:n], t, p_local)
        for j in range(n):
            g[j] = rates[j]
        q = outputs(y[0:n], t, p_local)
        out_tangent(q1, y[0:n], t, p_local, g, 1.0, zero[0:P_LOCAL])
        base = width * (1 + ns) * index
        acc[base] = t
        for j in range(m):
            acc[base + 1 + j] = q[j]
            acc[base + 1 + m + j] = q1[j]
        for kk in range(ns):
            column = n + kk * n
            # the direction's seed of the parameter row: its own window of it
            for c in range(P_LOCAL):
                pbuf[c] = 0.0
            col = cuda.const.array_like(dpc_t)[kk]
            for c in range(n_dp):
                pbuf[c] = p_local[col + c]
            out = base + width * (1 + kk)
            acc[out] = 0.0
            out_tangent(q1, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            for j in range(m):
                acc[out + 1 + j] = q1[j]
            tangent(sp, y[0:n], t, p_local, y[column : column + n], 0.0, pbuf)
            out_second(
                q1,
                y[0:n],
                t,
                p_local,
                y[column : column + n],
                0.0,
                pbuf,
                g,
                1.0,
                zero[0:P_LOCAL],
                sp,
                0.0,
                zero[0:P_LOCAL],
            )
            for j in range(m):
                acc[out + 1 + m + j] = q1[j]

    return node_values_and_tangents


def _dense_or_pattern(bp: _BlockPlan):
    """The block's sparsity pattern, or every column of every row when it has none."""
    n = bp.n
    if bp.pattern is not None:
        return bp.pattern
    return tuple(tuple(range(n)) for _ in range(n))


def _jacobian_inf_norm(bp: _BlockPlan, structure) -> MLIRDispatcher:
    """``||J||_inf`` from the block's negated Jacobian in its slots: its largest absolute row sum."""
    pattern = _dense_or_pattern(bp)
    lines = ["def jacobian_inf_norm(neg_a):", "    largest = 0.0"]
    for r in range(bp.n):
        if not pattern[r]:
            continue
        terms = " + ".join(
            f"math.fabs(_precision.REAL_NP(neg_a[{structure.slot(r, c)}]))"
            for c in pattern[r]
        )
        lines += [
            f"    row = {terms}",
            "    if row > largest:",
            "        largest = row",
        ]
    lines.append("    return largest")
    return compile_device_source("jacobian_inf_norm", lines, {"math": math, "np": np})


def _explicit_functions(plan: _Plan, bp: _BlockPlan, write, tangent) -> dict[str, Any]:
    """The device functions of a block's Tsit5 steps (no directions: ``bp.ns == 0``).

    ``k`` is ``(7, n)``. Row 0 holds ``f(t, y)`` on entry (first same as last:
    the previous step's row 6, or the node's rate), rows 1..6 the stages, and
    row 6 the rate at the candidate ``u``. As in Rodas5P, the step is one loop
    over the stages that calls the right-hand side in one place.
    """
    b, n = bp.b, bp.n
    len(bp.reads)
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
    c_t = np.asarray((T.C2, T.C3, T.C4, T.C5, T.C6, T.C7), dtype=_precision.REAL_NP)

    def make_combine(s):
        row = rows[s - 1]

        @cuda.jit(device=True)
        def combine(u, y, k, h):
            for j in range(n):
                acc = row[0] * k[0, j]
                for r in range(1, s):
                    acc += row[r] * k[r, j]
                u[j] = y[j] + h * acc

        return combine

    c1, c2, c3, c4, c5, c6 = (make_combine(s) for s in range(1, 7))

    @cuda.jit(device=True)
    def combine(s, u, y, k, h):
        if s == 1:
            c1(u, y, k, h)
        elif s == 2:
            c2(u, y, k, h)
        elif s == 3:
            c3(u, y, k, h)
        elif s == 4:
            c4(u, y, k, h)
        elif s == 5:
            c5(u, y, k, h)
        else:
            c6(u, y, k, h)

    @cuda.jit(device=True, inline="never")
    def tstep(y, u, g6, k, fbuf, p_local, t, h, pbuf, hseed, zero):
        """One Tsit5 step from ``(t, y)`` with ``k[0] = f(t, y)``: the candidate in ``u``, its rate in ``k[6]``."""
        cs = cuda.const.array_like(c_t)
        for s in range(1, 7):
            combine(s, u, y, k, h)
            if s == 5:
                for j in range(n):
                    g6[j] = u[j]  # the sixth stage's state, at t + h like the candidate
            write(u, t + cs[s - 1] * h, p_local, fbuf, pbuf, hseed, zero)
            for j in range(n):
                k[s, j] = fbuf[j]

    E = (T.E1, T.E2, T.E3, T.E4, T.E5, T.E6, T.E7)

    @cuda.jit(device=True)
    def terr(k, h, err):
        """The embedded error estimate, ``h sum_i e_i k_i``."""
        for j in range(n):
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
        for j in range(n):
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
        f"tstep_{b}": tstep,
        f"terr_{b}": terr,
        f"teig_{b}": teig,
        f"tdense_{b}": tdense,
    }


def _block_functions(
    plan: _Plan, bp: _BlockPlan, options, R, meth: _Method
) -> dict[str, Any]:
    """The device functions of one block, named with its index, for the kernel's namespace."""
    b, n, size, ns, _m, _mq = bp.b, bp.n, bp.size, bp.ns, bp.m, bp.mq
    P_LOCAL = plan.p_local
    n_reads = len(bp.reads)
    lu_dtype = np.float32 if meth.lu_fp32 else _precision.REAL_NP
    rhs = _wrap_rhs(plan, bp)
    tangent = make_tangent(rhs, n, P_LOCAL)
    # None where the block has no use for them; the device code calls them
    # only in branches it compiles for blocks that do, which ty cannot see.
    second: Any = make_second_tangent(rhs, n, P_LOCAL) if ns > 0 else None
    rhs_device = as_cuda_device(rhs)
    # -- seeds: the direction's dp plus the upstream sensitivities' Hermite coefficients
    N_DP = plan.n_dp
    dirs_t = _table(bp.dirs)
    dpc_t = _table(plan.dir_param_col)
    copies = tuple(
        (plan.hoff(b, u), hermite_slot(plan.blocks[u].hslot, 0), 4 * plan.blocks[u].m)
        for u in bp.reads
    )

    if copies:
        copy_t = np.asarray(copies, dtype=np.int32)

        @cuda.jit(device=True)
        def seed(kk, p_local, pbuf, hseed):
            for c in range(P_LOCAL):
                pbuf[c] = 0.0
            k = cuda.const.array_like(dirs_t)[kk]
            col = cuda.const.array_like(dpc_t)[k]
            for c in range(N_DP):
                pbuf[c] = p_local[col + c]
            cp = cuda.const.array_like(copy_t)
            for e in range(n_reads):
                for c in range(cp[e, 2]):
                    pbuf[cp[e, 1] + c] = hseed[kk, cp[e, 0] + c]

    else:

        @cuda.jit(device=True)
        def seed(kk, p_local, pbuf, hseed):
            for c in range(P_LOCAL):
                pbuf[c] = 0.0
            k = cuda.const.array_like(dirs_t)[kk]
            col = cuda.const.array_like(dpc_t)[k]
            for c in range(N_DP):
                pbuf[c] = p_local[col + c]

    # -- joint right-hand side [f, J S + J_p] and the sensitivity rows' df/dt --------------
    # Without directions the sensitivity loops are left out rather than run
    # zero times: numba types a loop body it never enters, and typing the
    # tangent call builds a derivative of that arity.
    if ns > 0:

        @cuda.jit(device=True)
        def write(z, t, p_local, out, pbuf, hseed, zero):
            values = rhs_device(z, t, p_local)
            for j in range(n):
                out[j] = values[j]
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
            values = rhs_device(z, t, p_local)
            for j in range(n):
                out[j] = values[j]

        @cuda.jit(device=True)
        def sens_dt(z, t, p_local, dT, pbuf, hseed, zero):
            pass

    explicit = _explicit_functions(plan, bp, write, tangent) if meth.explicit else {}
    if meth.kind == "tsit5":
        functions = {
            f"write_{b}": write,
            f"seed_{b}": seed,
            f"sens_dt_{b}": sens_dt,
            f"size_{b}": size,
            f"lu_size_{b}": 1,
            f"ipiv_{b}": 1,
            **explicit,
        }
        return functions

    # -- the matrix ---------------------------------------------------------------------
    if bp.pattern is None:
        structure = (
            colour_sparsity(bp.pattern) if bp.pattern is not None else dense_jacobian(n)
        )
        factorize, solve_local = R.dense_lu_solver(n)
        ipiv_size = n
        store = None
        if bp.pattern is not None:
            # coloured from the pattern onto the dense row-major slots; the
            # slots no colour owns are cleared before each write
            store = np.full(n * structure.n_colours, -1, dtype=np.int32)
            for row, cols in enumerate(bp.pattern):
                for col in cols:
                    store[row * structure.n_colours + structure.colour[col]] = (
                        row * n + col
                    )
        lu_size = n * n
        diagonal = tuple(r * n + r for r in range(n))
        needs_clear = store is not None

        class _Dense:
            def slot(self, r, c):
                return r * n + c

        slots = _Dense()
    else:
        solver = sparse_direct_solver_for(bp.pattern, meth.ordering, "never")
        if has_regimes(bp, meth):
            assert bp.block.regimes is not None
            masked = masked_solver_for(
                bp.pattern,
                bp.block.regimes.outside,
                meth.ordering,
                "never",
            )
            if masked is None:
                raise NotImplementedError(
                    "regimes need a factorisation small enough to unroll"
                )
            solver = masked
        structure = solver.compressed
        factorize, solve_local = solver.factorize_local, solver.solve_local
        ipiv_size = solver.ipiv_size
        store = structure.store_slots()
        lu_size = structure.size
        diagonal = structure.diagonal
        needs_clear = store is not None and lu_size > int((store >= 0).sum())
        slots = structure
    diag_t = np.asarray(diagonal, dtype=np.int32)

    if needs_clear:

        @cuda.jit(device=True)
        def clear(lu):
            for i in range(lu_size):
                lu[i] = lu_dtype(0.0)

    else:

        @cuda.jit(device=True)
        def clear(lu):
            pass

    REGIME_JAC = has_regimes(bp, meth) and bp.pattern is not None
    if REGIME_JAC:
        regimes = bp.block.regimes
        assert regimes is not None and bp.pattern is not None
        # Regime 0 keeps the block's colouring. A regime with settled states
        # colours the moving columns of the moving rows, on fewer sweeps, with
        # its seed rows after the block's own in the table.
        width = max(n, P_LOCAL)
        seeds = [structure.seed_table(P_LOCAL)]
        zero_row = structure.n_colours
        variants: list[tuple[list[int], list[list[tuple[int, int]]]]] = []
        next_row = structure.n_colours + 1
        for mask in regimes.outside:
            moving = [i for i in range(n) if i not in mask]
            if not mask:
                colour, n_col = structure.colour, structure.n_colours
                rows = list(range(n_col))
            elif not moving:
                # nothing is left in the matrix: no sweep but the one for df/dt
                colour, n_col, rows = {}, 0, []
            else:
                place = {i: q for q, i in enumerate(moving)}
                sub = colour_sparsity(
                    tuple(
                        tuple(place[c] for c in bp.pattern[i] if c in place)
                        for i in moving
                    )
                )
                colour = {i: sub.colour[place[i]] for i in moving}
                n_col = sub.n_colours
                rows = list(range(next_row, next_row + n_col))
                next_row += n_col
                table = np.zeros((n_col, width), dtype=_precision.REAL_NP)
                for i in moving:
                    table[colour[i], i] = 1.0
                seeds.append(table)
            stores: list[list[tuple[int, int]]] = [[] for _ in range(n_col)]
            for row in moving:
                for col in bp.pattern[row]:
                    if col not in mask:
                        stores[colour[col]].append((row, slots.slot(row, col)))
            variants.append((rows, stores))
        jac = R._make_regime_jacobian(
            n_vars=n,
            n_params=P_LOCAL,
            zero_row=zero_row,
            variants=variants,
            column=int(regimes.column),
            words=regimes.words,
            namespace=dict(
                cuda=cuda,
                float64=_precision.REAL_T,
                tangent_of=tangent,
                colour_seeds=np.concatenate(seeds),
                clear_matrix=clear,
                lu_dtype=lu_dtype,
            ),
            inline="never",
            batch=structure.n_colours + 1,
            coupling=0,
        )
    if not REGIME_JAC:
        jac = R._make_literal_seed_jacobian(
            n_vars=n,
            n_params=P_LOCAL,
            n_colours=structure.n_colours,
            store_table=store,
            namespace=dict(
                cuda=cuda,
                float64=_precision.REAL_T,
                tangent_of=tangent,
                colour_seeds=structure.seed_table(P_LOCAL),
                clear_matrix=clear,
                lu_dtype=lu_dtype,
            ),
            inline="never",
            batch=structure.n_colours + 1,
            coupling=0,
        )

    AUTO = meth.kind == "auto"
    if AUTO:
        jinf = _jacobian_inf_norm(bp, slots)
    else:
        # numba types the branch that never runs: a stub keeps the norm out of the build

        @cuda.jit(device=True)
        def jinf(neg_a):
            return 0.0

    # -- one Rosenbrock step ------------------------------------------------------------
    tab = meth.tableau
    N_ST = tab.stages
    c_rows, d_row, a_rows = tab.c, tab.d, tab.a
    T_AFTER = np.asarray((*tab.after, 0.0), dtype=_precision.REAL_NP)
    GAMMA = tab.gamma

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

    # The state rows go to the solver's buffer, the sensitivity rows stay in
    # ``work`` until their own solve -- as two loops, never as a branch
    # choosing between the two arrays, which the compiler turns into a select
    # of memref descriptors that the LLVM 7 translation cannot type. Every
    # coefficient is a literal and every loop has a constant trip count, so
    # each stage lowers to straight-line arithmetic; the stage number only
    # picks the function.
    def make_stage(s):
        c_row = c_rows[s]
        d = d_row[s]
        if s == 0:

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
                for j in range(n):
                    rhs_buf[j] = lu_dtype(work[j] + dt_use * d * dT[j])
                for j in range(n, size):
                    work[j] = work[j] + dt_use * d * dT[j]
                stage_solve(
                    lu,
                    ipiv,
                    rhs_buf,
                    k_stages,
                    0,
                    work,
                    y,
                    p_local,
                    t,
                    pbuf,
                    hseed,
                    zero,
                )

        elif d != 0.0:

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
                for j in range(n):
                    acc = c_row[0] * k_stages[0, j]
                    for k in range(1, s):
                        acc += c_row[k] * k_stages[k, j]
                    rhs_buf[j] = lu_dtype(work[j] + dt_use * d * dT[j] + acc * inv_dt)
                for j in range(n, size):
                    acc = c_row[0] * k_stages[0, j]
                    for k in range(1, s):
                        acc += c_row[k] * k_stages[k, j]
                    work[j] = work[j] + dt_use * d * dT[j] + acc * inv_dt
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

        else:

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
                for j in range(n):
                    acc = c_row[0] * k_stages[0, j]
                    for k in range(1, s):
                        acc += c_row[k] * k_stages[k, j]
                    rhs_buf[j] = lu_dtype(work[j] + acc * inv_dt)
                for j in range(n, size):
                    acc = c_row[0] * k_stages[0, j]
                    for k in range(1, s):
                        acc += c_row[k] * k_stages[k, j]
                    work[j] = work[j] + acc * inv_dt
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

    def make_advance(s):
        a_row = a_rows[s]

        @cuda.jit(device=True)
        def advance(u, y, k_stages):
            for j in range(size):
                acc = a_row[0] * k_stages[0, j]
                for k in range(1, s + 1):
                    acc += a_row[k] * k_stages[k, j]
                u[j] = y[j] + acc

        return advance

    stage_fns = [make_stage(s) for s in range(N_ST)]
    advance_fns = [make_advance(s) for s in range(len(a_rows))]
    DETECT = False
    if has_regimes(bp, meth):
        # The stage sums again, over the moving states of the warp's regime
        # only (ipiv[0]): one copy of each loop per regime, its bounds
        # literal. A settled state's stage values stay zero, which the kernel
        # sets when the regime changes, and its right-hand side entry is
        # never read by the regime's solve. An explicit state's row of the
        # matrix is its diagonal 1 / (h gamma) alone, so its stage value is
        # its right-hand side entry times h gamma.
        regimes = bp.block.regimes
        assert regimes is not None

        def runs(indices) -> list[tuple[int, int]]:
            out: list[tuple[int, int]] = []
            for i in sorted(indices):
                if out and out[-1][1] == i:
                    out[-1] = (out[-1][0], i + 1)
                else:
                    out.append((i, i + 1))
            return out

        every = set(range(n))

        def per_regime(body: str, sets, also: str = "", also_sets=None) -> list[str]:
            lines = ["    reg = ipiv[0]"]
            for word in range(len(regimes.masks)):
                lines.append(f"    if reg == {word}:")
                filled = False
                for text, chosen in ((body, sets), (also, also_sets)):
                    for lo, hi in runs(chosen[word]) if chosen is not None else ():
                        lines += [
                            f"        for j in range({lo}, {hi}):",
                            f"            {text}",
                        ]
                        filled = True
                if not filled:
                    lines.append("        pass")
            return lines

        moving = [every - mask for mask in regimes.masks]
        inside = [every - mask for mask in regimes.outside]
        args = "lu, ipiv, rhs_buf, k_stages, work, dT, y, p_local, t, dt_use, inv_dt, pbuf, hseed, zero"
        solved = []
        for st in range(N_ST):
            copy = compile_device_source(
                "stage_solve",
                [
                    "def stage_solve(lu, ipiv, rhs_buf, k_stages, dtg):",
                    "    solve_local(lu, ipiv, rhs_buf)",
                    *per_regime(
                        f"k_stages[{st}, j] = float64(rhs_buf[j])",
                        inside,
                        f"k_stages[{st}, j] = float64(rhs_buf[j] * dtg)",
                        regimes.explicit_sets,
                    ),
                ],
                dict(solve_local=solve_local, float64=_precision.REAL_NP),
            )
            total = "work[j]"
            if d_row[st] != 0.0:
                total += f" + dt_use * {d_row[st]!r} * dT[j]"
            if st > 0:
                acc = " + ".join(
                    f"{c_rows[st][k]!r} * k_stages[{k}, j]" for k in range(st)
                )
                total += f" + ({acc}) * inv_dt"
            solved.append(
                compile_device_source(
                    "stage",
                    [
                        f"def stage({args}):",
                        *per_regime(f"rhs_buf[j] = lu_dtype({total})", moving),
                        f"    stage_solve(lu, ipiv, rhs_buf, k_stages, lu_dtype(dt_use * {GAMMA!r}))",
                    ],
                    dict(stage_solve=copy, lu_dtype=lu_dtype),
                )
            )
        stage_fns = solved
        DETECT = any(regimes.detect)

    if DETECT:
        # The stiffness of the states a judged bit steps explicitly, as Auto
        # estimates a system's: from their rows of the Jacobian while they are
        # in the matrix, from the last two stages' arguments while they are out.
        assert regimes is not None and bp.pattern is not None
        in_matrix = ["def matrix_estimates(lu, ipiv, jn):", "    reg = ipiv[0]"]
        from_stages = [
            "def stage_estimates(ipiv, jn, work, fprev, k_stages):",
            "    reg = ipiv[0]",
        ]
        for v, word in enumerate(regimes.words):
            in_matrix.append(f"    if reg == {v}:")
            from_stages.append(f"    if reg == {v}:")
            first, second_ = ["        pass"], ["        pass"]
            for bit, judged in enumerate(regimes.detect):
                if not judged:
                    continue
                block_rows = regimes.explicit[bit]
                if word >> bit & 1:
                    # as Auto's estimate of an explicit step: 0 where neither the rate nor the
                    # state moved, huge where only the rate did
                    second_.append("        largest = 0.0")
                    for lo, hi in runs(block_rows):
                        second_ += [
                            f"        for j in range({lo}, {hi}):",
                            f"            du = max(math.fabs(float64(k_stages[{N_ST - 2}, j])), 1.0e-30)",
                            "            ratio = math.fabs(work[j] - fprev[j]) / du",
                            "            if ratio > largest:",
                            "                largest = ratio",
                        ]
                    second_.append(f"        jn[{1 + bit}] = largest")
                else:
                    first.append("        largest = 0.0")
                    for r in block_rows:
                        cols = [c for c in bp.pattern[r] if c not in regimes.outside[v]]
                        if not cols:
                            continue
                        terms = " + ".join(
                            f"math.fabs(float64(lu[{slots.slot(r, c)}]))" for c in cols
                        )
                        first += [
                            f"        row = {terms}",
                            "        if row > largest:",
                            "            largest = row",
                        ]
                    first.append(f"        jn[{1 + bit}] = largest")
            in_matrix += first
            from_stages += second_
        names = dict(math=math, float64=_precision.REAL_NP)
        matrix_estimates = compile_device_source(
            "matrix_estimates", in_matrix, names, inline="never"
        )
        stage_estimates = compile_device_source(
            "stage_estimates", from_stages, names, inline="never"
        )
    else:
        # numba types the branch that never runs: stubs keep the estimates out of the build

        @cuda.jit(device=True)
        def matrix_estimates(lu, ipiv, jn):
            pass

        @cuda.jit(device=True)
        def stage_estimates(ipiv, jn, work, fprev, k_stages):
            pass

    # The step is one loop over the stages with the block's right-hand side
    # called at one place in it: unrolled into eight call sites, numba copied
    # the inlined right-hand side eight times over at every level of the call
    # tree. The stage number picks the literal stage function.
    stage_args = "lu, ipiv, rhs_buf, k_stages, work, dT, y, p_local, t, dt_use, inv_dt, pbuf, hseed, zero"
    chain = [f"def stage(s, {stage_args}):"]
    for st in range(N_ST):
        chain += [
            f"    {'if' if st == 0 else 'elif'} s == {st}:",
            f"        s{st}({stage_args})",
        ]
    stage = compile_device_source(
        "stage",
        chain,
        {f"s{st}": fn for st, fn in enumerate(stage_fns)},
        inline="never",
    )
    # ``u`` after stage ``s``: ``y + sum_k a[s, k] k_k`` for the first ones, ``u + k_s`` after
    chain = ["def advance(s, u, y, k_stages):"]
    for st in range(len(a_rows)):
        chain += [
            f"    {'if' if st == 0 else 'elif'} s == {st}:",
            f"        a{st}(u, y, k_stages)",
        ]
    chain += [
        "    else:",
        f"        for j in range({size}):",
        "            u[j] += k_stages[s, j]",
    ]
    advance = compile_device_source(
        "advance", chain, {f"a{st}": fn for st, fn in enumerate(advance_fns)}
    )
    LAST = N_ST - 1

    @cuda.jit(device=True, inline="never")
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
        if DETECT:
            matrix_estimates(lu, ipiv, jn)
        sens_dt(y, t, p_local, dT, pbuf, hseed, zero)
        for d_ in range(n):
            lu[diag[d_]] += lu_dtype(dtgamma_inv)
        factorize(lu, ipiv)
        t_after = cuda.const.array_like(T_AFTER)
        fprev = cuda.local.array(n, _precision.REAL_T)
        for j in range(size):
            u[j] = y[j]
        write(u, t, p_local, work, pbuf, hseed, zero)
        for s in range(N_ST):
            stage(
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
            if s < LAST:
                advance(s, u, y, k_stages)
                if DETECT and s == LAST - 1:
                    # the rates at the argument of the stage before the last
                    for j in range(n):
                        fprev[j] = work[j]
                write(u, t + t_after[s] * dt_use, p_local, work, pbuf, hseed, zero)
        if DETECT:
            stage_estimates(ipiv, jn, work, fprev, k_stages)

    return {
        f"step_{b}": step,
        f"write_{b}": write,
        f"seed_{b}": seed,
        f"size_{b}": size,
        f"lu_size_{b}": lu_size,
        f"ipiv_{b}": ipiv_size,
        **explicit,
    }


def has_regimes(bp: _BlockPlan, meth: _Method) -> bool:
    """Whether the kernel votes on the system's regimes: Rodas5P, a pattern, no sensitivities."""
    return (
        bp.block.regimes is not None
        and bp.sink
        and meth.kind == "rodas"
        and bp.ns == 0
        and bp.pattern is not None
    )


def _hermite_writer(plan: _Plan, u: int, b: int) -> MLIRDispatcher:
    """Write the inputs' Hermite block for a step into ``p_local``, and their tangents' into ``hseed``."""
    up, rp = plan.blocks[u], plan.blocks[b]
    m, hslot, hoff = up.m, up.hslot, plan.hoff(b, u)
    dirs_t = _table(rp.dirs)
    upos_t = _table(up.pos)
    ns = rp.ns

    @cuda.jit(device=True)
    def hermite(p_local, hseed, t, h, qa, qa1, qb, qb1):
        p_local[hslot] = t
        p_local[hslot + 1] = h
        for j in range(m):
            c = hslot + 2 + 4 * j
            p_local[c] = qa[j]
            p_local[c + 1] = qa1[j]
            p_local[c + 2] = qb[j]
            p_local[c + 3] = qb1[j]
        for kk in range(ns):
            k = cuda.const.array_like(dirs_t)[kk]
            ku = cuda.const.array_like(upos_t)[k]
            for j in range(m):
                c = hoff + 4 * j
                if ku >= 0:
                    base = m + ku * m + j
                    hseed[kk, c] = qa[base]
                    hseed[kk, c + 1] = qa1[base]
                    hseed[kk, c + 2] = qb[base]
                    hseed[kk, c + 3] = qb1[base]
                else:
                    for e in range(4):
                        hseed[kk, c + e] = 0.0

    return hermite


# --- the kernel ----------------------------------------------------------------------


class _Source:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, indent: int, text: str = "") -> None:
        for line in text.split("\n"):
            self.lines.append(("    " * indent + line) if line else "")


def _emit_kernel(plan: _Plan, options, meth: _Method) -> str:
    """The kernel's source: the lane's buffers, the warp's votes, the step and the saves."""

    S = plan.blocks[-1]
    s, n, size = S.b, S.n, S.size
    IN = plan.blocks[0] if S.reads else None
    P = plan.p_local
    HAS_HOOK = S.block.hook is not None
    SAVE_HISTORY = bool(options.save_history)
    # A tabulating system keeps a node after every accepted step, for at most STEPS nodes, and
    # leaves their number in ``accepted_out``. Two nodes lie at most the share SPACING of |t|
    # apart: a longer step gets nodes inside it, from the continuous extension.
    TAB = S.block.tabulated is not None
    STEPS = int(options.save_steps)
    SPACING = float(options.node_spacing)
    REG = has_regimes(S, meth)
    real = "_precision.REAL_NP"
    tab = meth.tableau
    LAST = (
        tab.stages - 1
    )  # the stage whose increment ends the step and estimates its error
    judged = [bit for bit, on in enumerate(S.block.regimes.detect) if on] if REG else []
    src = _Source()
    w = src

    w(
        0,
        "def kernel(y0, times_all, params, dt0, rtol, atol, max_steps, time_rows, weights, "
        + ("table, rows, " if IN else "")
        + "hist, accepted_out, rejected_out, loop_out, hook_out):",
    )
    w(1, "i = cuda.blockIdx.x * TPB + cuda.threadIdx.x")
    w(
        1,
        "# the lanes of this warp that hold a trajectory: every one of them votes below",
    )
    w(1, "lane_mask = cuda.ballot_sync(0xFFFFFFFF, i < y0.shape[0])")
    w(1, "if i >= y0.shape[0]:")
    w(2, "return")
    w(1, "# one save grid shared by the ensemble, or one row per trajectory")
    w(1, "n_save = times_all.shape[0] // time_rows")
    w(1, "t_row = (i if time_rows > 1 else 0) * n_save")
    w(1, "times = times_all[t_row : t_row + n_save]")
    w(1, "tf = times[n_save - 1]")
    w(1, "dt_init = dt0 if dt0 > 0.0 else (tf - times[0]) * 1e-6")
    w(1, f"p_local = cuda.local.array({P}, {real})")
    w(1, f"pbuf = cuda.local.array({P}, {real})")
    w(1, f"zero = cuda.local.array({max(P, size)}, {real})")
    w(1, f"y_save = cuda.local.array({size if (HAS_HOOK or TAB) else 1}, {real})")
    w(1, f"for c in range({max(P, size)}):")
    w(2, "zero[c] = 0.0")
    w(1, f"for c in range({P}):")
    w(2, "p_local[c] = 0.0")
    w(1, f"for c in range({plan.n_params}):")
    w(2, "p_local[c] = params[i, c]")
    hcols = max(1, plan.hcols(s))
    w(1, f"hseed = cuda.local.array(({max(1, S.ns)}, {hcols}), {real})")
    w(1, f"for kk in range({max(1, S.ns)}):")
    w(2, f"for c in range({hcols}):")
    w(3, "hseed[kk, c] = 0.0")
    if meth.explicit:
        w(1, f"tk = cuda.local.array((7, {n}), {real})")
        for name in ("tg6", "tfb", "te"):
            w(1, f"{name} = cuda.local.array({n}, {real})")
    if meth.implicit:
        lu_t = "types.float32" if meth.lu_fp32 else "_precision.REAL_T"
        w(1, f"lu = cuda.local.array(LU_SIZE, {lu_t})")
        w(1, f"rhsb = cuda.local.array({n}, {lu_t})")
        w(1, "ipiv = cuda.local.array(IPIV_SIZE, np.int32)")
        w(1, f"k = cuda.local.array(({tab.stages}, {size}), {lu_t})")
        w(1, f"jn = cuda.local.array(5, {real})")
        w(1, "for c in range(5):")
        w(2, "jn[c] = 0.0")
        for name in ("work", "dT", "h3"):
            w(1, f"{name} = cuda.local.array({size}, {real})")
    for name in ("y", "u", "wl"):
        w(1, f"{name} = cuda.local.array({size}, {real})")
    w(1, f"for j in range({size}):")
    w(2, "y[j] = y0[i, j]")
    w(2, "wl[j] = weights[i, j]")
    if SAVE_HISTORY:
        w(2, "hist[i, 0, j] = y0[i, j]")
    w(1, "t = times[0]")
    w(1, "save_idx = 1")
    w(1, "n_steps = 0")
    w(1, "accepted = 0")
    w(1, "rejected = 0")
    w(1, "dt = dt_init")
    w(1, "ep1 = 1.0")
    w(1, "ep2 = 1.0")
    w(1, "lep1 = 0.0")
    if meth.kind == "auto":
        first = bool(meth.switch.stiff_first)
        w(1, "# the lane's wish for the next step's method, and the warp's choice")
        w(1, f"want = {first}")
        w(1, f"mode = {first}")
        w(1, "cnt = 0")
        w(1, "eig = 0.0")
    if meth.explicit:
        w(1, "tok = False  # whether tk[0] holds f(t, y)")
    if REG:
        w(1, "wish_s = 0")
        w(1, "reg_prev = 0")
        w(1, "regw = 0")
        for bit in judged:
            w(
                1,
                f"# whether the kernel lets bit {bit}'s states out of the matrix, and its count of stiff steps",
            )
            w(1, f"free{bit} = False")
            w(1, f"cnt{bit} = 0")
    if IN is not None:
        mq = IN.mq
        w(
            1,
            "# the inputs: this lane's row of the table, and the piece its time lies in",
        )
        w(1, "row = rows[i]")
        w(1, "jq = 0")
        for name in ("qa", "qa1", "qb", "qb1"):
            w(1, f"{name} = cuda.local.array({mq}, {real})")
        if HAS_HOOK:
            w(1, "js = 0  # the piece the last save lay in, and the inputs there")
            for name in ("qs", "qs1"):
                w(1, f"{name} = cuda.local.array({mq}, {real})")
        w(1, "while table[row, jq + 1, 0] < t:")
        w(2, "jq += 1")
        w(1, "table_eval(table, row, jq, t, qa, qa1)")
        w(1, "hermite(p_local, hseed, t, 1.0, qa, qa1, qa, qa1)")
    if HAS_HOOK:
        # (its extent is read from the array: the kernel does not depend on the number of saves)
        w(1, "for j in range(hook_out.shape[1]):")
        w(2, "hook_out[i, j] = 0.0")
        w(1, f"for j in range({size}):")
        w(2, "y_save[j] = y0[i, j]")
        w(1, "save_hook(0, y_save, times[0], p_local, hook_out[i], pbuf, hseed)")

    if TAB:
        w(1, "# the first node, at the start")
        w(1, "node_hook(0, y, t, p_local, hook_out[i], pbuf, zero)")
        w(1, "n_nodes = 1")
        w(1, "lost = False")

    def by_mode(indent: int, emit) -> None:
        """``emit(kind, indent)`` for the method. Under Auto it emits both, and the warp's mode picks one."""
        if meth.kind == "rodas":
            emit("r", indent)
        elif meth.kind == "tsit5":
            emit("t", indent)
        else:
            # two ifs, not if/else: an else touching the same arrays as its if
            # becomes a select of memref descriptors the LLVM 7 translation rejects
            w(indent, "if mode:")
            emit("r", indent + 1)
            w(indent, "if not mode:")
            emit("t", indent + 1)

    def error_norm(y_new_expr, k7_expr, indent: int) -> None:
        """``err_norm`` over the states and the directions."""
        n_error = size if (options.spec is None or options.spec.error_control) else n
        w(indent, "err_local = 0.0")
        w(indent, f"for r in range({size}):")
        w(indent + 1, f"y_new = {y_new_expr('r')}")
        w(indent + 1, "scale = atol + rtol * max(math.fabs(y[r]), math.fabs(y_new))")
        w(indent + 1, f"e = wl[r] * {k7_expr('r')} / scale")
        w(indent + 1, "err_local += e * e")
        w(indent, f"err_norm = math.sqrt(err_local / {n_error})")

    def controller(indent: int, kind: str) -> None:
        """The step proposal. An accepted step leaves its error in the controller's history."""
        w(indent, "if math.isnan(err_norm) or err_norm > 1e18:")
        w(indent + 1, "own_err = 1e18")
        w(indent, "elif err_norm == 0.0:")
        w(indent + 1, "own_err = 1e-18")
        w(indent, "else:")
        w(indent + 1, "own_err = err_norm")
        gains, order = (
            (meth.rodas_gains, tab.order) if kind == "r" else (meth.tsit_gains, T.ORDER)
        )
        e3 = gains.exponents(order)[2]
        w(indent, "lse = math.log(own_err)")
        if e3 == 0.0:
            # err^E1 ep1^E2 as one exp of the logs, the history's log kept from its own step
            w(indent, f"factor = SAFETY * math.exp(E1_{kind} * lse + E2_{kind} * lep1)")
        else:
            w(
                indent,
                f"factor = SAFETY * own_err**E1_{kind} * ep1**E2_{kind} * ep2**E3_{kind}",
            )
        w(indent, f"if factor < FMIN_{kind}:")
        w(indent + 1, f"factor = FMIN_{kind}")
        w(indent, f"elif factor > FMAX_{kind}:")
        w(indent + 1, f"factor = FMAX_{kind}")
        w(indent, "dt_new = dt_use * factor")

    def auto_vote(indent: int) -> None:
        """The warp's method for the next step: Rodas5P if any lane about to step wants it.

        It uses separate ifs throughout, with no else and no conditional
        expressions, because the LLVM 7 translation rejects what numba makes of
        them here.
        """
        a = meth.switch
        w(indent, "vote = False")
        w(indent, "if cuda.any_sync(lane_mask, running and want):")
        w(indent + 1, "vote = True")
        w(indent, "if vote and not mode:")
        w(indent + 1, f"dt = dt * {float(a.dtfac)!r}")
        w(indent, "if mode and not vote:")
        w(indent + 1, f"dt = dt / {float(a.dtfac)!r}")
        w(indent, "mode = vote")

    def auto_update(indent: int) -> None:
        """Count stiff and non-stiff steps in a row and turn the lane's wish over when a count passes its limit.

        Runs after every attempt, accepted or not, as OrdinaryDiffEq.jl's
        ``choose_algorithm!`` runs in each step's footer.
        """
        a = meth.switch
        w(
            indent,
            "# stiff: an explicit step of the next size would leave Tsit5's stability region",
        )
        w(indent, f"stiffness = eig * dt / {TSIT5_STABILITY_SIZE!r}")
        w(indent, f"stol = {float(a.nonstifftol)!r}")
        w(indent, "if mode:")
        w(indent + 1, f"stol = {float(a.stifftol)!r}")
        w(indent, "if stiffness > stol:")
        w(indent + 1, "if cnt < 0:")
        w(indent + 2, "cnt = 0")
        w(indent + 1, "cnt += 1")
        w(indent, "if not (stiffness > stol):")
        w(indent + 1, "if cnt > 0:")
        w(indent + 2, "cnt = 0")
        w(indent + 1, "cnt -= 1")
        w(indent, f"if cnt > {int(a.maxstiffstep)}:")
        w(indent + 1, "want = True")
        w(indent, f"if cnt < -{int(a.maxnonstiffstep)}:")
        w(indent + 1, "want = False")

    # -- the loop --
    w(
        1,
        "# Every lane of the warp stays in the loop until all are done, so that the warp can vote.",
    )
    w(1, "while True:")
    w(2, "running = save_idx < n_save and t < tf and n_steps < max_steps")
    w(2, "if not cuda.any_sync(lane_mask, running):")
    w(3, "break")
    if meth.kind == "auto":
        auto_vote(2)
    # With regimes a lane reads its inputs before the warp votes, since its
    # wish reads them: the step's set-up moves under the guard.
    g = 2
    if REG:
        w(2, "dt_use = 1e-30")
        w(2, "clamped = False")
        w(2, "t_end = t")
        w(2, "if running:")
        g = 3
    else:
        w(2, "if not running:")
        w(3, "continue  # this lane is done")
    w(g, "dt_use = dt")
    w(g, "clamped = False")
    w(g, "if dt_use < 1e-30:")
    w(g + 1, "dt_use = 1e-30")
    w(g, "t_end = t + dt_use")
    if IN is not None or TAB:
        w(g, "# a table ends where the solve does: the last step ends there exactly")
        w(g, "if t_end >= tf:")
        w(g + 1, "t_end = tf")
        w(g + 1, "dt_use = tf - t")
        w(g + 1, "clamped = True")
    if IN is not None:
        w(
            g,
            "# the inputs where the step ends, from the table's piece around that time,",
        )
        w(g, "# and with those where it starts the step's Hermite block")
        w(g, "je = jq")
        w(g, "while table[row, je + 1, 0] < t_end:")
        w(g + 1, "je += 1")
        w(g, "table_eval(table, row, je, t_end, qb, qb1)")
        w(g, "if math.isnan(qb[0]):")
        w(
            g + 1,
            "# The table's row failed (its last node is not a number). The lane stops, and",
        )
        w(g + 1, "# everything it has yet to save shows the failure.")
        w(g + 1, f"for jj in range({size}):")
        w(g + 2, "y[jj] = qb[0]")
        w(g + 1, "n_steps = max_steps")
        w(g, "hermite(p_local, hseed, t, dt_use, qa, qa1, qb, qb1)")
    if REG:
        regimes = S.block.regimes
        assert regimes is not None
        column = int(regimes.column)
        w(
            3,
            "# the approximations this lane is in over the step (the wish may read the",
        )
        w(
            3,
            "# step size from the regime column, which holds it until the word is set)",
        )
        w(3, f"p_local[{column}] = dt_use")
        w(
            3,
            "wish_s = int(wish(y, t, p_local) + 0.5) & int(wish(y, t_end, p_local) + 0.5)",
        )
        for bit in judged:
            w(3, f"if not free{bit}:")
            w(4, f"wish_s = wish_s & {~(1 << bit) & 0xF}")
        w(2, "# the warp's regime: the approximations every lane about to step is in")
        w(2, "reg = 0")
        for bit in range(len(regimes.masked)):
            w(
                2,
                f"if not cuda.any_sync(lane_mask, running and ((wish_s >> {bit}) & 1) == 0):",
            )
            w(3, f"reg += {1 << bit}")
        w(2, "if not running:")
        w(3, "continue  # this lane is done")
        w(2, "# the right-hand side reads the word from the row, the solver from ipiv")
        w(2, "reg = REGVAR[reg]  # the variant compiled for the word")
        w(2, f"p_local[{column}] = float(REGWORD[reg])")
        w(2, "ipiv[0] = reg")
        w(2, "regw = REGWORD[reg]")
        w(2, "if reg != reg_prev:")
        w(3, "# the stage values of the states that settle now are zero from here on")
        w(3, f"for jj in range({n}):")
        w(4, f"for st in range({tab.stages}):")
        w(5, "k[st, jj] = 0.0")
        w(3, "reg_prev = reg")

    def attempt(kind: str, ind: int) -> None:
        if kind == "r":
            w(
                ind,
                "step(y, u, work, dT, k, lu, ipiv, rhsb, p_local, t, dt_use, pbuf, hseed, zero, jn)",
            )
            error_norm(
                lambda j: f"u[{j}] + k[{LAST}, {j}]", lambda j: f"k[{LAST}, {j}]", ind
            )
        else:
            w(ind, "if not tok:")
            w(ind + 1, "write(y, t, p_local, tfb, pbuf, hseed, zero)")
            w(ind + 1, f"for j in range({n}):")
            w(ind + 2, "tk[0, j] = tfb[j]")
            w(ind + 1, "tok = True")
            w(ind, "tstep(y, u, tg6, tk, tfb, p_local, t, dt_use, pbuf, hseed, zero)")
            w(ind, "terr(tk, dt_use, te)")
            error_norm(lambda j: f"u[{j}]", lambda j: f"te[{j}]", ind)
        w(ind, "accept = err_norm <= 1.0 and not math.isnan(err_norm)")
        controller(ind, kind)

    by_mode(2, attempt)
    w(2, "if accept:")
    w(3, "ep2 = ep1")
    w(3, "ep1 = own_err")
    w(3, "lep1 = lse")
    w(2, "# a step cut short by the end of the solve does not lower the proposal")
    w(2, "if accept and clamped and dt_new < dt:")
    w(3, "dt_new = dt")
    w(2, "dt = dt_new")
    if judged:
        regimes = S.block.regimes
        assert regimes is not None
        for bit in judged:
            w(
                2,
                f"# bit {bit}: would its states, stepped explicitly, be stable over the next step?",
            )
            w(2, f"stf = jn[{1 + bit}] * dt / {float(tab.reach)!r}")
            w(2, f"stol = {float(regimes.stifftol)!r}")
            w(2, f"if ((regw >> {bit}) & 1) == 1:")
            w(3, f"stol = {float(regimes.nonstifftol)!r}")
            w(2, "if stf > stol:")
            w(3, f"if cnt{bit} < 0:")
            w(4, f"cnt{bit} = 0")
            w(3, f"cnt{bit} += 1")
            w(2, "if not (stf > stol):")
            w(3, f"if cnt{bit} > 0:")
            w(4, f"cnt{bit} = 0")
            w(3, f"cnt{bit} -= 1")
            w(2, f"if cnt{bit} > {int(regimes.maxstiffstep)}:")
            w(3, f"free{bit} = False")
            w(2, f"if cnt{bit} < -{int(regimes.maxnonstiffstep)}:")
            w(3, f"free{bit} = True")
    w(2, "if accept:")
    w(3, "t_old = t")

    def store(
        value: str,
        ind: int,
        row: str = "save_idx",
        history: bool = SAVE_HISTORY,
        hook: bool = HAS_HOOK,
    ) -> None:
        if history:
            w(ind, f"hist[i, {row}, jj] = {value}")
        if hook:
            w(ind, f"y_save[jj] = {value}")
        if not (history or hook):
            w(ind, "pass")

    def extension_coefficients(kind: str, ind: int, always: bool = False) -> None:
        if kind != "r":
            return
        w(
            ind,
            "# the continuous extension's three stage combinations, once a step and only when it saves;",
        )
        w(ind, "# work and dT are free until the next step rewrites them")
        w(
            ind,
            "if True:"
            if always
            else "if save_idx < n_save and times[save_idx] <= t_end + 1e-12 * max(1.0, math.fabs(times[save_idx])):",
        )
        w(ind + 1, f"for jj in range({size}):")
        for name, row in zip(("work", "dT", "h3"), tab.extension):
            terms = " + ".join(
                f"{c!r} * k[{st}, jj]" for st, c in enumerate(row) if c != 0.0
            )
            w(ind + 2, f"{name}[jj] = ({terms or '0.0'})")

    def save(kind: str, ind: int) -> None:
        if kind == "r":
            w(ind, "# the Rosenbrock continuous extension")
            w(ind, f"for jj in range({size}):")
            w(ind + 1, f"y_new = u[jj] + k[{LAST}, jj]")
            w(
                ind + 1,
                "val = theta1 * y[jj] + theta * (y_new + theta1 * (work[jj] + theta * (dT[jj] + theta * h3[jj])))",
            )
            store("val", ind + 1)
        else:
            w(ind, "# Tsit5's continuous extension")
            w(ind, "tdense(y, tk, dt_use, theta, tfb)")
            w(ind, f"for jj in range({size}):")
            store("tfb[jj]", ind + 1)

    def advance(kind: str, ind: int) -> None:
        auto = meth.kind == "auto"
        if kind == "r":
            if auto:
                w(ind, "eig = jn[0]")
                w(ind, "tok = False")
            w(ind, f"for jj in range({size}):")
            w(ind + 1, f"y[jj] = u[jj] + k[{LAST}, jj]")
        else:
            if auto:
                w(ind, "eig = teig(u, tg6, tk)")
            w(ind, f"for jj in range({size}):")
            w(ind + 1, "y[jj] = u[jj]")
            w(ind, f"for jj in range({n}):")
            w(ind + 1, "tk[0, jj] = tk[6, jj]  # first same as last")

    if TAB:
        # the nodes inside the step need the continuous extension whether or not a save does
        extension_coefficients("r", 3, always=True)
    elif meth.kind == "rodas":
        extension_coefficients("r", 3)
    elif meth.kind == "auto":
        w(3, "if mode:")
        extension_coefficients("r", 4)
    w(
        3,
        "while save_idx < n_save and times[save_idx] <= t_end + 1e-12 * max(1.0, math.fabs(times[save_idx])):",
    )
    w(4, "theta = (times[save_idx] - t_old) / dt_use")
    w(4, "theta1 = 1.0 - theta")
    by_mode(4, save)
    if HAS_HOOK:
        if IN is not None:
            # The step's polynomial is what the step integrates against, and inside a long
            # step it is not the table. A save reads the table's own piece around its time,
            # as a block that holds those values wherever it is evaluated. The next step
            # writes its own block before anything reads one.
            w(4, "if js < jq:")
            w(5, "js = jq")
            w(4, "while table[row, js + 1, 0] < times[save_idx]:")
            w(5, "js += 1")
            w(4, "table_eval(table, row, js, times[save_idx], qs, qs1)")
            w(
                4,
                "hermite(p_local, hseed, times[save_idx], 1.0, qs, qs1, qs, qs1)",
            )
        w(
            4,
            "save_hook(save_idx, y_save, times[save_idx], p_local, hook_out[i], pbuf, hseed)",
        )
    w(4, "save_idx += 1")
    if TAB and SPACING > 0.0:
        w(
            3,
            "# The step is the solver's own. Its readers want nodes no further apart than",
        )
        w(
            3,
            "# SPACING |t|, and a node costs a call of the hook, not a step: the states",
        )
        w(3, "# between the step's ends come from the continuous extension.")
        w(3, "if math.fabs(t_old) > 0.0:")
        w(4, f"parts = int(dt_use / ({SPACING!r} * math.fabs(t_old))) + 1")
        w(4, "if parts > 64:")
        w(5, "parts = 64")
        w(4, "for part in range(1, parts):")
        w(5, "theta = part / parts")
        w(5, "theta1 = 1.0 - theta")
        w(5, f"for jj in range({size}):")
        w(6, f"y_new = u[jj] + k[{LAST}, jj]")
        w(
            6,
            "y_save[jj] = theta1 * y[jj] + theta * (y_new + theta1 * (work[jj] + theta * (dT[jj] + theta * h3[jj])))",
        )
        w(5, f"if n_nodes >= {STEPS - 1}:")
        w(6, "lost = True")
        w(5, f"if n_nodes < {STEPS - 1}:")
        w(
            6,
            "node_hook(n_nodes, y_save, t_old + theta * dt_use, p_local, hook_out[i], pbuf, zero)",
        )
        w(6, "n_nodes += 1")
    by_mode(3, advance)
    w(3, "t = t_end")
    w(3, "accepted += 1")
    if TAB:
        w(3, "# a node at the step's end")
        w(3, f"if n_nodes >= {STEPS - 1}:")
        w(4, "lost = True  # no place left for it")
        w(3, f"if n_nodes < {STEPS - 1}:")
        w(4, "node_hook(n_nodes, y, t, p_local, hook_out[i], pbuf, zero)")
        w(4, "n_nodes += 1")
    if IN is not None:
        w(
            3,
            "# the next step starts where this one ended, in the same piece of the table",
        )
        w(3, f"for j in range({IN.mq}):")
        w(4, "qa[j] = qb[j]")
        w(4, "qa1[j] = qb1[j]")
        w(3, "jq = je")
    if meth.kind == "auto":
        auto_update(3)
    w(2, "else:")
    w(3, "rejected += 1")
    if meth.kind == "auto":
        w(
            3,
            "# a rejected attempt counts towards the switch too (its estimate is the attempt's own)",
        )
        w(3, "if mode:")
        w(4, "eig = jn[0]")
        w(3, "if not mode:")
        w(4, "eig = teig(u, tg6, tk)")
        auto_update(3)
    w(2, "n_steps += 1")

    w(1, "# save times past this trajectory's own end hold its final state")
    w(1, "while save_idx < n_save:")
    w(2, f"for jj in range({size}):")
    store("y[jj]", 3)
    if HAS_HOOK:
        w(
            2,
            "save_hook(save_idx, y_save, times[save_idx], p_local, hook_out[i], pbuf, hseed)",
        )
    w(2, "save_idx += 1")
    if not SAVE_HISTORY:
        w(1, f"for jj in range({size}):")
        store("y[jj]", 2, row="0", history=True, hook=False)
    if TAB:
        w(1, "if t < tf or lost:")
        w(
            2,
            "# It gave up, or ran out of places for its nodes. A last node at the end time holds a",
        )
        w(
            2,
            "# state that is not a number, so that whatever reads the table shows the failure.",
        )
        w(2, f"for jj in range({size}):")
        w(3, "y[jj] = (t - t) / (t - t)")
        w(2, "node_hook(n_nodes, y, tf, p_local, hook_out[i], pbuf, zero)")
        w(2, "n_nodes += 1")
        w(1, "accepted_out[i] = n_nodes")
    else:
        w(1, "accepted_out[i] = accepted")
    w(1, "rejected_out[i] = rejected")
    w(1, "loop_out[i] = n_steps")
    return "\n".join(src.lines) + "\n"


@functools.cache
def make_generated_kernel(system: System, n_params: int, options):
    """The kernel of one system, one trajectory per thread.

    ``options`` is the :class:`~modax._options.KernelOptions`. Returns
    ``(kernel, trajectories_per_block)``. The kernel takes the standard
    argument list, with the table and each trajectory's row of it before the
    outputs when the system reads inputs.
    """
    from modax import _rodas5P as R

    spec: SensitivitySpec | None = options.spec
    plan = plan_system(system, n_params, spec)
    tpb = int(options.trajectories_per_block)
    # numba's SSA pass recurses once per basic block, and this kernel has many.
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    bp = plan.blocks[-1]
    meth = resolve_method(bp, options)
    namespace: dict[str, Any] = dict(
        cuda=cuda,
        np=np,
        types=types,
        math=math,
        SAFETY=SAFETY,
        GAMMA=meth.tableau.gamma,
        TPB=tpb,
    )
    # the controller of each method: its error order, gains and step-ratio bounds
    tab = meth.tableau
    for kind, gains, order, fmin, fmax in (
        ("r", meth.rodas_gains, tab.order, tab.factor_min, tab.factor_max),
        ("t", meth.tsit_gains, T.ORDER, T.FACTOR_MIN, T.FACTOR_MAX),
    ):
        namespace[f"E1_{kind}"], namespace[f"E2_{kind}"], namespace[f"E3_{kind}"] = (
            gains.exponents(order)
        )
        namespace[f"FMIN_{kind}"], namespace[f"FMAX_{kind}"] = fmin, fmax
    functions = _block_functions(plan, bp, options, R, meth)
    suffix = f"_{bp.b}"
    for name, value in functions.items():
        namespace[name.removesuffix(suffix)] = value
    namespace["LU_SIZE"] = namespace.pop("lu_size")
    namespace["IPIV_SIZE"] = namespace.pop("ipiv")
    namespace["save_hook"] = _make_hook(plan, bp, namespace["seed"])
    if system.tabulated is not None:
        if meth.kind != "rodas" or bp.reads or system.hook is not None:
            raise ValueError(
                "a tabulating solve takes Rodas5P, no inputs and no save hook"
            )
        namespace["node_hook"] = _make_node_hook(plan, bp)
    if has_regimes(bp, meth):
        regimes = system.regimes
        assert regimes is not None
        namespace["REGVAR"] = regimes.variant
        namespace["REGWORD"] = tuple(regimes.words)  # ty: ignore[invalid-argument-type]
        namespace["wish"] = (
            _wrap(plan, bp, "wish", "user_wish", regimes.wish, 1)
            if bp.reads
            else as_cuda_device(regimes.wish)
        )
    if bp.reads:
        inputs = plan.blocks[0]
        namespace["table_eval"] = table_eval_fn(inputs.m, inputs.ns)
        namespace["hermite"] = _hermite_writer(plan, 0, bp.b)
    source = _emit_kernel(plan, options, meth)
    if os.environ.get("MODAX_KERNEL_DUMP"):
        print(source)
    jit_options: dict[str, Any] = (
        {}
        if options.max_registers is None
        else {"max_registers": options.max_registers}
    )
    kernel = _compile_kernel(source, namespace, jit_options)
    if options.cache:
        enable_content_cache(kernel)
    return kernel, tpb


def _compile_kernel(
    source: str, namespace: dict[str, Any], jit_options: dict[str, Any]
):
    import hashlib
    import linecache

    filename = (
        f"<modax generated kernel {hashlib.sha256(source.encode()).hexdigest()[:12]}>"
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope: dict[str, Any] = {}
    exec(compile(source, filename, "exec"), _precision.namespace(namespace), scope)  # noqa: S102
    kernel = scope["kernel"]
    kernel._generated_source = source
    return cuda.jit(**jit_options)(kernel)
