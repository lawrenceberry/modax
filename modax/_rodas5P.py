"""Rodas5P's tableau and step-size bounds, the dense LU and the Jacobian writer."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Callable

import numpy as np
import numpy.typing as npt

from modax import _precision
from modax._target import TARGET, consteval, cuda
from modax._target import DeviceFunction as MLIRDispatcher

if TYPE_CHECKING:
    from modax._sparsity import CompressedJacobian, Pattern

# fmt: off
# Rodas5P W-transformed coefficients (Steinebach 2023, BIT 63:27).
# Matches the Julia Rodas5P / GPURodas5P tableau. Stages 6-8 reuse the FSAL
# accumulation (u += k6, u += k7) so no A7/A8 rows are needed.
GAMMA = 0.21193756319429014

A21 = 3.0
A31 = 2.849394379747939
A32 = 0.45842242204463923
A41 = -6.954028509809101
A42 = 2.489845061869568
A43 = -10.358996098473584
A51 = 2.8029986275628964
A52 = 0.5072464736228206
A53 = -0.3988312541770524
A54 = -0.04721187230404641
A61 = -7.502846399306121
A62 = 2.561846144803919
A63 = -11.627539656261098
A64 = -0.18268767659942256
A65 = 0.030198172008377946

C21 = -14.155112264123755
C31 = -17.97296035885952
C32 = -2.859693295451294
C41 = 147.12150275711716
C42 = -1.41221402718213
C43 = 71.68940251302358
C51 = 165.43517024871676
C52 = -0.4592823456491126
C53 = 42.90938336958603
C54 = -5.961986721573306
C61 = 24.854864614690072
C62 = -3.0009227002832186
C63 = 47.4931110020768
C64 = 5.5814197821558125
C65 = -0.6610691825249471
C71 = 30.91273214028599
C72 = -3.1208243349937974
C73 = 77.79954646070892
C74 = 34.28646028294783
C75 = -19.097331116725623
C76 = -28.087943162872662
C81 = 37.80277123390563
C82 = -3.2571969029072276
C83 = 112.26918849496327
C84 = 66.9347231244047
C85 = -40.06618937091002
C86 = -54.66780262877968
C87 = -9.48861652309627

C2 = 0.6358126895828704
C3 = 0.4095798393397535
C4 = 0.9769306725060716
C5 = 0.4288403609558664
# C6 = C7 = C8 = 1.0

# Time-derivative ("d_i") coefficients. The stage RHS carries an additional
# dt*d_i*df/dt term (Hairer-Wanner II.7); without it, the method drops below
# order 5 when df/dt is nonzero. d6 = d7 = d8 = 0.
D1 = GAMMA  # = 0.21193756319429014
D2 = -0.42387512638858027
D3 = -0.3384627126235924
D4 =  1.8046452872882734
D5 =  2.325825639765069

# The continuous extension: y(theta) = (1 - theta) y0 + theta (y1 + (1 - theta)
# (w + theta (d + theta h))), each of w, d and h a combination of the eight
# stages with these weights.
DENSE_W = (25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204,
           0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493)
DENSE_D = (-9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796,
           20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372)
DENSE_H = (11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643,
           -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722)
# fmt: on


# The step controller: the error order the exponents divide by, and how far a
# step may grow or shrink at once.
ORDER = 6
FACTOR_MIN = 0.2
FACTOR_MAX = 6.0


DENSE_ROWS = (DENSE_W, DENSE_D, DENSE_H)


@functools.cache
def dense_terms() -> MLIRDispatcher:
    """``terms(k, j) -> (w, d, h)``: element ``j`` of the continuous extension's three stage combinations."""

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def terms(k, j):
        out = ()
        for row in consteval(DENSE_ROWS):
            acc = consteval(row[0]) * k[0, j]
            for s in consteval(range(1, 8)):
                acc = acc + consteval(row[s]) * k[s, j]
            out = out + (acc,)
        return out

    return terms


@functools.cache
def picked_dense(
    states: tuple[int, ...], size: int
) -> tuple[MLIRDispatcher, MLIRDispatcher, MLIRDispatcher]:
    """The continuous extension of ``states`` alone, every index a literal.

    Returns ``terms(k, work, dT, h3)``, which writes the three stage
    combinations of those states, ``value(theta, y, u, k, work, dT, h3,
    out)``, which writes their values at ``theta``, and ``start(out,
    src)``, which copies them from ``src`` and sets the other ``size`` minus
    ``len(states)`` elements of ``out`` to NaN, so a hook that reads one
    returns NaN.
    """
    others = tuple(j for j in range(size) if j not in set(states))

    # ``row`` arrives as a constant tuple, which folds once this is inlined
    @cuda.jit(device=True, experimental_ast_transforms=True)
    def combination(k, row, j):
        acc = row[0] * k[0, j]
        for s in consteval(range(1, 8)):
            acc = acc + row[s] * k[s, j]
        return acc

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def terms(k, work, dT, h3):
        for j in consteval(states):
            work[j] = combination(k, DENSE_W, j)
            dT[j] = combination(k, DENSE_D, j)
            h3[j] = combination(k, DENSE_H, j)

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def value(theta, y, u, k, work, dT, h3, out):
        theta1 = 1.0 - theta
        for j in consteval(states):
            out[j] = theta1 * y[j] + theta * (
                u[j] + k[7, j] + theta1 * (work[j] + theta * (dT[j] + theta * h3[j]))
            )

    @cuda.jit(device=True, experimental_ast_transforms=True)
    def start(out, src):
        for j in consteval(states):
            out[j] = src[j]
        for j in consteval(others):
            out[j] = math.nan

    return terms, value, start


@functools.cache
def dense_lu_solver(n_vars: int) -> tuple[MLIRDispatcher, MLIRDispatcher]:
    """Build a dense LU with partial pivoting, one system per thread.

    The kernel uses it when it has no sparsity pattern: a right-looking LU over
    the thread's own row-major buffer, then both triangular solves in place. It
    returns the same ``(factorize_local, solve_local)`` pair that
    :py:obj:`sparse_direct_solver <modax._sparse_direct.sparse_direct_solver>`
    builds from a pattern, so the kernel has no branch.

    It replaced nvmath's block-collective ``LUPivotSolver``, which needed shared
    memory and a barrier around every factorisation. Matrices of tens of
    variables are too small for cooperation between threads to pay off.
    """
    n = n_vars

    @cuda.jit(device=True)
    def factorize_local(lu, ipiv):
        for i in range(n):
            # Partial pivoting: the largest remaining entry in this column.
            max_val = abs(lu[i * n + i])
            pivot = i
            for k in range(i + 1, n):
                val = abs(lu[k * n + i])
                if val > max_val:
                    max_val = val
                    pivot = k
            ipiv[i] = pivot

            if pivot != i:
                for j in range(n):
                    tmp = lu[i * n + j]
                    lu[i * n + j] = lu[pivot * n + j]
                    lu[pivot * n + j] = tmp

            # A singular column is left alone rather than guarded against: the
            # Rosenbrock-W property tolerates an approximate factorisation, and
            # the step controller rejects whatever comes out of one that is not.
            piv = lu[i * n + i]
            if piv != 0.0:
                inv_piv = 1.0 / piv
                for k in range(i + 1, n):
                    factor = lu[k * n + i] * inv_piv
                    lu[k * n + i] = factor
                    for j in range(i + 1, n):
                        lu[k * n + j] -= factor * lu[i * n + j]

    @cuda.jit(device=True)
    def solve_local(lu, ipiv, rhs):
        # Forward substitution through L, applying the pivots as they come.
        for i in range(n):
            pivot = ipiv[i]
            if pivot != i:
                tmp = rhs[i]
                rhs[i] = rhs[pivot]
                rhs[pivot] = tmp
            acc = rhs[i]
            for j in range(i):
                acc -= lu[i * n + j] * rhs[j]
            rhs[i] = acc
        # Back substitution through U.
        for i in range(n - 1, -1, -1):
            acc = rhs[i]
            for j in range(i + 1, n):
                acc -= lu[i * n + j] * rhs[j]
            rhs[i] = acc / lu[i * n + i]

    return factorize_local, solve_local


# Direction sets per jvp call. Several seeds in one call share one Enzyme entry
# function, so once nvJitLink has inlined it the primal work the sweeps have in
# common -- for an ODE whose coefficients depend on t alone, all of it -- is one
# computation for LLVM to CSE rather than one per sweep. On a 50-state stiff
# system that was the difference between 580 ms and 509 ms at N128, on top of
# the literal seeds. numba-enzyme accepts up to 8 sets per call (its _MAX_DIRECTIONS), so
# 12 colours take two calls.
SEED_BATCH = (
    8 if TARGET == "cuda" else 1
)  # Enzyme's CPU entry takes one direction a sweep


def _make_literal_seed_jacobian(
    *,
    n_vars: int,
    n_params: int,
    n_colours: int,
    store_table: npt.NDArray[np.int32] | None,
    seed_table: npt.NDArray[np.floating],
    tangent_of,
    clear_matrix: MLIRDispatcher,
    lu_dtype,
    inline: str,
) -> MLIRDispatcher:
    """The Jacobian writer with every colour's seed row a literal, unrolled by ``consteval``.

    ``store_table`` maps ``(row, colour)`` to a slot, with ``-1`` for none. With
    ``None`` the layout is the plain colour grid, entry ``(row, g)`` at
    ``row * n_colours + g``. The time sweep (``df/dt`` into ``dT``) is one more
    direction of the same calls. The directions go in the fewest batches of at
    most :data:`SEED_BATCH`, equal in size and padded with zero directions, so
    Enzyme lowers the primal for one arity only.
    """
    zero_row = n_colours
    n_directions = n_colours + 1
    n_batches = -(-n_directions // SEED_BATCH)
    batch = -(-n_directions // n_batches)

    def slots_for(g: int) -> tuple[tuple[int, int], ...]:
        if store_table is None:
            return tuple((row, row * n_colours + g) for row in range(n_vars))
        slots = (int(store_table[row * n_colours + g]) for row in range(n_vars))
        return tuple((row, slot) for row, slot in enumerate(slots) if slot >= 0)

    # (state seed row, time seed, whether it is the time sweep, the (row, slot)
    # stores): the colours, the time direction, then zero directions to fill the
    # last batch, whose results are not read
    directions = [(g, 0.0, False, slots_for(g)) for g in range(n_colours)]
    directions.append((zero_row, 1.0, True, ()))
    directions += [(zero_row, 0.0, False, ())] * (-len(directions) % batch)
    groups = tuple(
        tuple(directions[i : i + batch]) for i in range(0, len(directions), batch)
    )
    seeds = np.asarray(seed_table, dtype=_precision.REAL_NP)
    real = _precision.REAL_T

    @cuda.jit(device=True, inline=inline, experimental_ast_transforms=True)
    def write_negated_jacobian(y_local, t, p_row, lu, dT):
        seed = cuda.const.array_like(seeds)
        clear_matrix(lu)
        if consteval(batch == 1):
            column = cuda.local.array(n_vars, real)
            for g, dt_seed, is_time, stores in consteval(directions):
                tangent_of(
                    column,
                    y_local,
                    t,
                    p_row,
                    seed[g, 0:n_vars],
                    dt_seed,
                    seed[zero_row, 0:n_params],
                )
                if consteval(is_time):
                    for row in consteval(range(n_vars)):
                        dT[row] = column[row]
                for row, slot in consteval(stores):
                    lu[slot] = lu_dtype(-column[row])
        else:
            block = cuda.local.array((batch, n_vars), real)
            for group in consteval(groups):
                dirs = ()
                for g, dt_seed, is_time, stores in consteval(group):
                    dirs = dirs + (
                        seed[g, 0:n_vars],
                        dt_seed,
                        seed[zero_row, 0:n_params],
                    )
                tangent_of(block, y_local, t, p_row, *dirs)
                for k, (g, dt_seed, is_time, stores) in consteval(enumerate(group)):
                    if consteval(is_time):
                        for row in consteval(range(n_vars)):
                            dT[row] = block[k, row]
                    for row, slot in consteval(stores):
                        lu[slot] = lu_dtype(-block[k, row])

    return write_negated_jacobian


_SQRT_EPS = math.sqrt(float(np.finfo(np.float64).eps))
JACOBIAN_STEP_PER_RTOL = 0.1
"""The Jacobian's relative difference step as a fraction of ``rtol``, where that exceeds ``sqrt(eps)``."""


def make_difference_jacobian(
    *,
    ode_write: MLIRDispatcher,
    structure: CompressedJacobian,
    pattern: Pattern | None,
    clear_matrix: MLIRDispatcher,
    lu_dtype: type,
    slot_of: Callable[[int, int], int] | None = None,
) -> MLIRDispatcher:
    """The Jacobian writer of the CPU target without Enzyme: forward differences of ``ode_write``.

    The contract of :func:`_make_literal_seed_jacobian`'s writer (``-df/dy``
    into the layout's slots of ``lu``, ``df/dt`` into ``dT``).
    ``ode_write(y, t, p, out)`` stores the rates. The colouring is used the
    same way: the columns of a group share no row, so one right-hand side
    evaluated with the whole group perturbed yields every entry of the group,
    ``n_colours + 2`` evaluations a step with the one at the base point.

    Column ``c`` is stepped by ``sqrt(eps) max(|y_c|, typical)``: the
    forward-difference step for a component of size ``|y_c|``, with
    ``typical`` the size of a component that is zero or far below it. Without
    a floor of that kind a small component is stepped by so little that the
    difference drowns in the rounding of ``f``, whose other terms need not be
    small: an entry for a state of size 1e-6 beside a forcing term of order
    one is wrong in the third digit. Each entry is divided by the step its
    own column took, which is why this is written against the pattern and
    not as a directional derivative along the group's indicator. Time is
    stepped by ``sqrt(eps) max(|t|, scale)``.

    The relative step is ``sqrt(eps)`` only for a tight solve: it is
    ``max(sqrt(eps), 0.1 rtol)``. ``sqrt(eps)`` is the best step for a function
    computed to double precision and far too small for one that is not. A
    Jacobian need not be finer than the solve it serves, and a looser solve
    is where a cheaper right-hand side is likely.

    ``typical``, the time ``scale`` and ``rtol`` are not arguments, so that
    the kernel calls this writer as it calls Enzyme's. They are the last
    three entries of the lane's parameter row, where the lane puts
    ``atol / rtol``, the first step and ``rtol``
    (:py:obj:`driver_column <modax._differences.driver_column>`).

    Forward differences at ``sqrt(eps)`` leave each entry with rounding noise
    of about ``1e-8`` of its size, which changes with the last digit of the
    input. With the float64 linear solve that is what limits how reproducible
    a solve is: a parameter moved by one unit in its last place moves a
    Robertson solution by ``1e-10`` (``1e-15`` with the exact Jacobian in this
    writer's place).

    The step can land where the function has no value. RECFAST freezes helium
    below ``x_He = 1e-8``, where its rate equation would overflow at late
    times. A state resting just under that guard was stepped over it, the
    probe returned NaN, and with a NaN in the matrix every step was rejected
    until ``max_steps`` ran out. A group whose difference comes out
    non-finite is therefore differenced again with the step reversed, which
    stays on the state's own side of such a guard. For the same reason the
    step stays as small as rounding allows.

    With no pattern every column is its own colour and every row an entry.
    ``slot_of(row, col)`` places an entry where the layout is not the
    structure's own.
    """
    from modax._differences import driver_column

    n_vars, n_colours = structure.n_vars, structure.n_colours
    if slot_of is None:
        slot_of = structure.slot
    rows_of = (
        tuple(tuple(range(n_vars)) for _ in range(n_vars))
        if pattern is None
        else tuple(
            tuple(r for r, cols in enumerate(pattern) if c in cols)
            for c in range(n_vars)
        )
    )
    groups: list[list[int]] = [[] for _ in range(n_colours)]
    for c, g in enumerate(structure.colour):
        groups[g].append(c)
    entries = [[(r, c) for c in group for r in rows_of[c]] for group in groups]
    col_start = np.cumsum([0, *(len(g) for g in groups)]).astype(np.int32)
    col_index = np.array([c for g in groups for c in g], dtype=np.int32)
    ent_start = np.cumsum([0, *(len(e) for e in entries)]).astype(np.int32)
    ent_row = np.array([r for e in entries for r, _ in e], dtype=np.int32)
    ent_col = np.array([c for e in entries for _, c in e], dtype=np.int32)
    ent_slot = np.array([slot_of(r, c) for e in entries for r, c in e], dtype=np.int32)
    real = _precision.REAL_T

    @cuda.jit(device=True)
    def write_negated_jacobian(y_local, t, p_row, lu, dT):
        base = cuda.local.array(n_vars, real)
        moved = cuda.local.array(n_vars, real)
        y_moved = cuda.local.array(n_vars, real)
        clear_matrix(lu)
        ode_write(y_local, t, p_row, base)
        typical = driver_column(p_row, 0)
        relative = max(_SQRT_EPS, JACOBIAN_STEP_PER_RTOL * driver_column(p_row, 2))
        for j in range(n_vars):
            y_moved[j] = y_local[j]
        for g in range(n_colours):
            sign = 1.0
            for attempt in range(2):
                for a in range(col_start[g], col_start[g + 1]):
                    c = col_index[a]
                    y_moved[c] = y_local[c] + sign * relative * max(
                        abs(y_local[c]), typical
                    )
                ode_write(y_moved, t, p_row, moved)
                finite = True
                for a in range(ent_start[g], ent_start[g + 1]):
                    c = ent_col[a]
                    r = ent_row[a]
                    # the step taken, after rounding into y_moved
                    entry = -(moved[r] - base[r]) / (y_moved[c] - y_local[c])
                    finite = finite and math.isfinite(entry)
                    lu[ent_slot[a]] = lu_dtype(entry)
                for a in range(col_start[g], col_start[g + 1]):
                    c = col_index[a]
                    y_moved[c] = y_local[c]
                if finite:
                    break
                sign = -1.0
        t_moved = t + relative * max(abs(t), driver_column(p_row, 1))
        ode_write(y_local, t_moved, p_row, moved)
        for j in range(n_vars):
            dT[j] = (moved[j] - base[j]) / (t_moved - t)

    return write_negated_jacobian
