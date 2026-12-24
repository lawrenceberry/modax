"""Enzyme on the CPU target: its sweeps, its Jacobian and its stack arrays.

What is checked here is what only the CPU target's Enzyme path does: the
forward sweeps numba-enzyme builds for modax against JAX autodiff, to rounding,
the CUDA branch's Jacobian writer fed with them, the conditions a function
must meet and the error when it does not, and that a derivative is built
once per function object. Everything here skips without Enzyme.
"""

import math
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numba import njit
from numba.core.errors import TypingError

from modax import Rodas5P, _target, solve
from modax._sparse_direct import sparse_direct_solver_for
from modax._sparsity import dense_jacobian, normalize_sparsity

jax.config.update("jax_enable_x64", True)

if _target.TARGET == "cpu":
    try:
        from numba_enzyme import inkernel
    except ImportError:
        ENZYME = False
    else:
        ENZYME = inkernel.unavailable() is None
else:
    ENZYME = False

pytestmark = pytest.mark.skipif(not ENZYME, reason="checks of Enzyme on the CPU target")

if ENZYME:
    from modax import _rodas5P as R
    from modax._sensitivity import make_second_tangent, make_tangent

N = 6
N_P = 3


def chain(y, t, p):
    """A nonlinear lower-bidiagonal chain with explicit time dependence."""
    return (
        -p[0] * y[0] + math.sin(t) * p[2],
        p[0] * y[0] - (p[1] + 0.1) * y[1] * (1.0 + 0.01 * y[1]),
        p[0] * y[1] - (p[1] + 0.2) * y[2] * (1.0 + 0.01 * y[2]) + math.cos(p[2] * t),
        p[0] * y[2] - (p[1] + 0.3) * y[3] * (1.0 + 0.01 * y[3]),
        p[0] * y[3] - (p[1] + 0.4) * y[4] * (1.0 + 0.01 * y[4]),
        p[0] * y[4] - (p[1] + 0.5) * y[5] * math.exp(0.1 * y[5] * t),
    )


def chain_jax(y, t, p):
    return jnp.stack(
        [
            -p[0] * y[0] + jnp.sin(t) * p[2],
            p[0] * y[0] - (p[1] + 0.1) * y[1] * (1.0 + 0.01 * y[1]),
            p[0] * y[1] - (p[1] + 0.2) * y[2] * (1.0 + 0.01 * y[2]) + jnp.cos(p[2] * t),
            p[0] * y[2] - (p[1] + 0.3) * y[3] * (1.0 + 0.01 * y[3]),
            p[0] * y[3] - (p[1] + 0.4) * y[4] * (1.0 + 0.01 * y[4]),
            p[0] * y[4] - (p[1] + 0.5) * y[5] * jnp.exp(0.1 * y[5] * t),
        ]
    )


Y = np.array([1.3, -0.7, 2.0e-6, 0.4, 0.0, 1.1])
T = 0.37
P = np.array([2.0, 0.5, 1.5])


def row(p):
    """A parameter row longer than the function reads, as a kernel's local row can be."""
    return np.concatenate([p, [1.0e-2, 1.0e-3, 1.0e-9]])


DIRECTIONS = {
    "state": (np.array([0.3, -1.0, 2.0, 0.0, 0.5, 1.0]), 0.0, np.zeros(N_P)),
    "small state": (np.array([0.0, 0.0, 1.0e-6, 0.0, 0.0, 0.0]), 0.0, np.zeros(N_P)),
    "time": (np.zeros(N), 1.0, np.zeros(N_P)),
    "flow": (np.array([0.3, -1.0, 2.0e-6, 0.0, 0.5, 1.0]), 1.0, np.zeros(N_P)),
    "parameters": (np.zeros(N), 0.0, np.array([1.0, -2.0, 0.5])),
    "all": (np.array([0.1, 0.2, 0.0, 0.3, 0.0, -0.4]), 0.7, np.array([0.0, 1.0, 0.0])),
}
POINT = (jnp.asarray(Y), jnp.asarray(T), jnp.asarray(P))


def _as_jax(direction):
    return tuple(jnp.asarray(x) for x in direction)


def _first(direction):
    return np.asarray(jax.jvp(chain_jax, POINT, _as_jax(direction))[1])


def _second(u, v):
    def along_u(y, t, p):
        return jax.jvp(chain_jax, (y, t, p), _as_jax(u))[1]

    return np.asarray(jax.jvp(along_u, POINT, _as_jax(v))[1])


# Rounding of a handful of operations on numbers of order one, not a step.
RTOL = 1e-13


def _close(out, exact):
    np.testing.assert_allclose(out, exact, rtol=RTOL, atol=RTOL * np.abs(exact).max())


# --- the sweeps --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(DIRECTIONS))
def test_enzyme_tangent_matches_autodiff(name):
    tangent = make_tangent(chain, N, N, N_P)
    out = np.full(N, np.nan)
    tangent(out, Y, T, row(P), *DIRECTIONS[name])
    _close(out, _first(DIRECTIONS[name]))


def test_enzyme_tangent_reads_only_the_state_of_an_augmented_vector():
    """The state is the head of a longer vector and the row ends with the launch's columns."""
    tangent = make_tangent(chain, N, N, N_P)
    out = np.full(N, np.nan)
    augmented = np.concatenate([Y, np.full(2 * N, np.nan)])
    tangent(out, augmented, T, row(P), *DIRECTIONS["all"])
    _close(out, _first(DIRECTIONS["all"]))


@pytest.mark.parametrize(
    "u, v, w",
    [
        ("state", "state", None),
        ("parameters", "state", None),
        ("all", "time", None),
        ("flow", "flow", None),
        ("flow", "flow", "state"),
        ("all", "flow", "all"),
        ("all", "all", "parameters"),
    ],
)
def test_enzyme_second_tangent_matches_autodiff(u, v, w):
    """The second direction's parameter part counts too."""
    second = make_second_tangent(chain, N, N, N_P)
    out = np.full(N, np.nan)
    zero = (np.zeros(N), 0.0, np.zeros(N_P))
    varies = zero if w is None else DIRECTIONS[w]
    second(out, Y, T, row(P), *DIRECTIONS[u], *DIRECTIONS[v], *varies)
    exact = _second(DIRECTIONS[u], DIRECTIONS[v])
    if w is not None:
        exact = exact + _first(DIRECTIONS[w])
    _close(out, exact)


def one_value(y, t, p):
    return (math.sin(y[0] * p[0]) * t,)


def bare_value(y, t, p):
    return math.sin(y[0] * p[0]) * t


@pytest.mark.parametrize("fn", [one_value, bare_value])
def test_a_quantity_of_one_value(fn):
    """numba-enzyme lowers no one-tuple; the sweep differentiates its element."""
    y, p = np.array([0.3]), np.array([2.0, 0.0, 0.0, 0.0])
    dy, dp = np.array([1.5]), np.array([0.25])
    exact = math.cos(0.6) * (1.5 * 2.0 + 0.3 * 0.25) * 0.7 + math.sin(0.6) * 0.5
    out = np.full(1, np.nan)
    make_tangent(fn, 1, 1, 1)(out, y, 0.7, p, dy, 0.5, dp)
    np.testing.assert_allclose(out[0], exact, rtol=RTOL)
    second = np.full(1, np.nan)
    make_second_tangent(fn, 1, 1, 1)(
        second, y, 0.7, p, dy, 0.5, dp, np.zeros(1), 0.0, np.zeros(1),
        dy, 0.5, dp,
    )  # fmt: skip
    np.testing.assert_allclose(second[0], exact, rtol=RTOL)


def _scaled(factor):
    def scaled(y, t, p):
        return (factor * y[0] * y[0], p[0] * y[0])

    return scaled


def test_two_closures_of_the_same_source_get_their_own_derivatives():
    """numba-enzyme's own CPU cache is keyed on source text, and would give both the first's."""
    y, p = np.array([3.0]), np.array([1.0])
    one, zero = np.ones(1), np.zeros(1)
    results = []
    for factor in (2.0, 5.0):
        out = np.full(2, np.nan)
        make_tangent(_scaled(factor), 2, 1, 1)(out, y, 0.0, p, one, 0.0, zero)
        results.append(out[0])
    assert results == [2.0 * 2.0 * 3.0, 2.0 * 5.0 * 3.0]


def test_a_derivative_is_built_once_however_many_threads_ask():
    def raced(y, t, p):
        return (y[0] * p[0], y[0] - t)

    tangent = make_tangent(raced, 2, 1, 1)

    def caller():
        @njit
        def call(out, y, p):
            tangent(out, y, 0.0, p, y, 0.0, p)

        return call

    before = len(inkernel.BUILDS)
    threads = [
        threading.Thread(target=lambda: caller()(np.zeros(2), np.ones(1), np.ones(1)))
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    built = [record["what"] for record in inkernel.BUILDS[before:]]
    assert built == ["first order"]
    assert make_tangent(raced, 2, 1, 1) is tangent


def test_a_sweep_takes_contiguous_arrays():
    tangent = make_tangent(chain, N, N, N_P)

    @njit
    def strided(out, y, p):
        tangent(out, y[::2], 0.1, p, y[::2], 0.0, p)

    with pytest.raises(TypingError, match="contiguous 1-D float64"):
        strided(np.zeros(N), np.zeros(2 * N), row(P))


# --- what a differentiated function may contain -----------------------------------------


def _with_local(size):
    @_target.cuda.jit(device=True)
    def helper(y):
        buffer = _target.cuda.local.array(size, _target.types.float64)
        for j in range(buffer.shape[0]):
            buffer[j] = y[0] * (j + 1)
        total = 0.0
        for j in range(buffer.shape[0]):
            total += buffer[j]
        return total

    def uses_local(y, t, p):
        return (helper(y) * p[0], y[0])

    return uses_local


def test_a_constant_size_local_array_is_differentiated():
    """1 + 2 + 3 = 6 copies of ``y[0] p[0]``: a stack array, which Enzyme follows."""
    out = np.full(2, np.nan)
    make_tangent(_with_local(3), 2, 1, 1)(
        out, np.array([2.0]), 0.0, np.array([0.5]), np.ones(1), 0.0, np.zeros(1)
    )
    np.testing.assert_array_equal(out, [6.0 * 0.5, 1.0])


@njit
def _allocating_square(n, x):
    buffer = np.zeros(n)
    buffer[0] = x * x
    return buffer[0]


def allocates(y, t, p):
    buffer = np.zeros(int(p[1]))
    buffer[0] = y[0] * y[0]
    return (buffer[0], y[0])


def allocates_in_a_callee(y, t, p):
    return (_allocating_square(int(p[1]), y[0]), y[0])


@pytest.mark.parametrize("fn", [allocates, allocates_in_a_callee])
def test_an_allocation_is_refused_not_differentiated(fn):
    tangent = make_tangent(fn, 2, 1, 2)

    @njit
    def call(out, y, p):
        tangent(out, y, 0.0, p, y, 0.0, p)

    with pytest.raises(Exception, match="allocates from numba's heap"):
        call(np.zeros(2), np.ones(1), np.array([1.0, 2.0]))


def test_a_stack_array_starts_as_zeros_and_is_its_own():
    local = _target.cuda.local.array

    @njit
    def fill(k):
        a = local(4, np.float64)
        b = local((2, 3), np.float64)
        total = 0.0
        for i in range(4):
            total += a[i]
            a[i] = k
        for i in range(2):
            for j in range(3):
                total += b[i, j]
                b[i, j] = k
        return total, a[3], b[1, 2], b.shape[0], b.shape[1]

    assert fill(7.0) == (0.0, 7.0, 7.0, 2, 3)
    assert fill(8.0) == (0.0, 8.0, 8.0, 2, 3)

    @njit
    def runtime_size(n):
        return local(n, np.float64).sum()

    assert runtime_size(5) == 0.0


# --- the Jacobian writer, as the kernels build it ----------------------------------------


@pytest.mark.parametrize("layout", ["grid", "packed"])
def test_the_literal_seed_jacobian_matches_autodiff(layout):
    """The kernel's own writer, one direction a sweep, with the Enzyme tangent."""
    pattern = normalize_sparsity(np.tril(np.triu(np.ones((N, N), dtype=bool), -1)), N)
    if layout == "grid":
        structure, used = dense_jacobian(N), None
    else:
        structure = sparse_direct_solver_for(pattern, "amd").compressed
        used = pattern

    @_target.cuda.jit(device=True)
    def clear(lu):
        for i in range(lu.shape[0]):
            lu[i] = 0.0

    writer = R._make_literal_seed_jacobian(
        n_vars=N,
        n_params=N_P,
        n_colours=structure.n_colours,
        store_table=structure.store_slots(),
        seed_table=structure.seed_table(N_P),
        tangent_of=make_tangent(chain, N, N, N_P),
        clear_matrix=clear,
        lu_dtype=np.float64,
        inline="never",
    )
    lu = np.full(structure.size, np.nan)
    dT = np.full(N, np.nan)
    writer(Y, T, P, lu, dT)
    at = (jnp.asarray(Y), T, jnp.asarray(P))
    jac = np.asarray(jax.jacfwd(chain_jax)(*at))
    scale = np.abs(jac).max()
    for r in range(N):
        for c in range(N) if used is None else used[r]:
            assert abs(-lu[structure.slot(r, c)] - jac[r, c]) <= RTOL * scale
    _close(dT, np.asarray(jax.jacfwd(chain_jax, argnums=1)(*at)))


def test_sensitivities_of_a_stiff_solve_match_differenced_solves():
    """Robertson's dy/dp from the joint solve, against central differences of whole solves."""
    from tests.test_cpu_target import ROBERTSON_P, ROBERTSON_T, ROBERTSON_Y0, robertson

    def final(p):
        return solve(
            robertson, ROBERTSON_Y0, ROBERTSON_T, p, rtol=1e-10, atol=1e-14,
            method=Rodas5P(lu_precision="fp64"),
        )[0, -1]  # fmt: skip

    jac = np.asarray(jax.jacfwd(final)(jnp.asarray(ROBERTSON_P)))[:, 0, :]
    for k in range(3):
        h = 1e-4 * ROBERTSON_P[0, k]
        up, down = ROBERTSON_P.copy(), ROBERTSON_P.copy()
        up[0, k] += h
        down[0, k] -= h
        column = (np.asarray(final(up)) - np.asarray(final(down))) / (2.0 * h)
        np.testing.assert_allclose(jac[:, k], column, rtol=1e-5, atol=1e-12)
