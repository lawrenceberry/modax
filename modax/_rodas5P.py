"""The Rodas5P kernel: one thread per trajectory, every buffer thread-local."""

from __future__ import annotations

import functools
from typing import (
    Callable,
    Iterator,
)

import numpy as np
import numpy.typing as npt
from numba_cuda_mlir import cuda
from numba_cuda_mlir.descriptor import MLIRDispatcher

from modax._codegen import compile_device_source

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
# fmt: on


# The step controller: the error order the exponents divide by, and how far a
# step may grow or shrink at once.
ORDER = 6
FACTOR_MIN = 0.2
FACTOR_MAX = 6.0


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
# computation for LLVM to CSE rather than one per sweep. On DISCO-EB that was
# the difference between 580 ms and 509 ms at N128, on top of the literal
# seeds. numba-enzyme accepts up to 8 sets per call (its _MAX_DIRECTIONS), so
# 12 colours take two calls.
SEED_BATCH = 8


def _make_literal_seed_jacobian(
    *,
    n_vars: int,
    n_params: int,
    n_colours: int,
    store_table: npt.NDArray[np.int32] | None,
    namespace: dict[str, object],
    inline: str = "always",
    batch: int | None = None,
    coupling: int = 0,
) -> MLIRDispatcher:
    """Generate the Jacobian writer with every colour's seed row spelled out.

    ``store_table`` maps ``(row, colour)`` to a slot, with ``-1`` for none. With
    ``None`` the layout is the plain colour grid, entry ``(row, g)`` at
    ``row * n_colours + g``. The time sweep (``df/dt`` into ``dT``) is one more
    direction of the same calls. With ``batch`` the directions go in equal
    batches of at most that many, padded with zero directions, so Enzyme lowers
    the primal for one arity only.

    ``coupling`` adds that many directions seeded at run time. The writer then
    also takes ``p_seed``, a ``(coupling, n_params)`` array of parameter seeds,
    and ``coup``, a ``(coupling, n_vars)`` array that receives
    ``df/dp . p_seed[k]`` for each. The split kernel uses this to seed an
    upstream block's error through its Hermite values and read off the error
    rate it hands down.
    """
    zero_row = n_colours
    n_directions = n_colours + 1 + coupling
    if batch is None:
        batch = SEED_BATCH
    else:
        n_batches = -(-n_directions // min(int(batch), SEED_BATCH))
        batch = -(-n_directions // n_batches)

    def slots_for(g: int) -> Iterator[tuple[int, int]]:
        for row in range(n_vars):
            if store_table is None:
                yield row, row * n_colours + g
            else:
                slot = int(store_table[row * n_colours + g])
                if slot >= 0:
                    yield row, slot

    # (state seed row, time seed, parameter seed): the colours, the time
    # direction, the coupling directions, then zero directions to fill the
    # last batch (their results are not read)
    zero_p = f"seed[{zero_row}, 0:{n_params}]"
    directions = [(g, "0.0", zero_p) for g in range(n_colours)] + [
        (zero_row, "1.0", zero_p)
    ]
    directions += [(zero_row, "0.0", f"p_seed[{k}]") for k in range(coupling)]
    directions += [(zero_row, "0.0", zero_p)] * (-len(directions) % batch)

    def stores(
        direction: tuple[int, str, str], value_of: Callable[[int], str]
    ) -> list[str]:
        g, dt_seed, p_seed = direction
        if dt_seed == "1.0":
            return [f"    dT[{row}] = {value_of(row)}" for row in range(n_vars)]
        if p_seed.startswith("p_seed"):
            k = p_seed[len("p_seed[") : -1]
            return [f"    coup[{k}, {row}] = {value_of(row)}" for row in range(n_vars)]
        if g == zero_row:
            return []  # padding
        return [
            f"    lu[{slot}] = lu_dtype(-{value_of(row)})" for row, slot in slots_for(g)
        ]

    lines = [
        "def write_negated_jacobian(y_local, t, p_row, lu, dT"
        + (", p_seed, coup):" if coupling else "):"),
        "    seed = cuda.const.array_like(colour_seeds)",
        f"    column = cuda.local.array({n_vars}, float64)",
        "    clear_matrix(lu)",
    ]
    if batch > 1:
        lines.append(f"    block = cuda.local.array(({batch}, {n_vars}), float64)")
    for start in range(0, len(directions), batch):
        group = directions[start : start + batch]
        if len(group) == 1:
            g, dt_seed, p_seed = group[0]
            lines.append(
                f"    tangent_of(column, y_local, t, p_row, seed[{g}, 0:{n_vars}], {dt_seed}, {p_seed})"
            )
            lines += stores(group[0], lambda row: f"column[{row}]")
        else:
            dirs = ", ".join(
                f"seed[{g}, 0:{n_vars}], {dt_seed}, {p_seed}"
                for g, dt_seed, p_seed in group
            )
            lines.append(f"    tangent_of(block, y_local, t, p_row, {dirs})")
            for k, direction in enumerate(group):
                lines += stores(direction, lambda row, k=k: f"block[{k}, {row}]")
    return compile_device_source(
        "write_negated_jacobian", lines, namespace, inline=inline
    )
