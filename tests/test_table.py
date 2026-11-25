"""Two solves composed through a table: one keeps quantities at its own steps, the other reads them."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import modax
from modax import Auto, Regimes, Rodas5P, Table, Tabulate, Tsit5

jax.config.update("jax_enable_x64", True)
cuda = pytest.importorskip("numba_cuda_mlir.cuda")

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

T_END = 2.0
T_SPAN = np.linspace(0.0, T_END, 5)
TOL = dict(rtol=1e-9, atol=1e-11)
A = np.array([0.4, 1.0, 2.0])  # the backgrounds' decay rates, one row of the table each
K = np.array([0.3, 3.0])  # the readers' rates
CAPACITY = 512


def background(y, t, p):
    """``b' = -a b``, so ``b = exp(-a t)`` from ``b(0) = 1``."""
    return (-p[0] * y[0],)


def quantities(y, t, p):
    return (y[0], y[0] * y[0])


def reader(y, t, p, u):
    """``y0' = -k y0 + b`` and ``y1' = b^2 - y1``, both from 0."""
    return (-p[0] * y[0] + u[0], u[1] - y[1])


def hook(y, t, p, u):
    return (y[0] + u[0], u[1])


def tabulate(a, capacity=CAPACITY, t_span=T_SPAN, **kw):
    """One background per entry of ``a``: ``(history, table[, stats])``."""
    return modax.solve(
        background,
        jnp.array([1.0]),
        t_span,
        jnp.asarray(a)[:, None],
        tabulate=Tabulate(quantities, capacity=capacity),
        **TOL,
        **kw,
    )


def read(table, k, t_span=T_SPAN, **kw):
    return modax.solve(
        reader,
        jnp.zeros(2),
        t_span,
        jnp.asarray(k)[:, None],
        inputs=table,
        **{**TOL, **kw},
    )


def exact_reader(a, k, t):
    """The readers' two states for backgrounds ``a`` and rates ``k``, ``(N, len(t), 2)``."""
    a, k, t = np.asarray(a)[:, None], np.asarray(k)[:, None], np.asarray(t)[None, :]
    y0 = (np.exp(-a * t) - np.exp(-k * t)) / (k - a)
    y1 = (np.exp(-2.0 * a * t) - np.exp(-t)) / (1.0 - 2.0 * a)
    return np.stack([y0, y1], axis=-1)


@pytest.fixture(scope="module")
def table():
    return tabulate(A)[1]


# --- the table --------------------------------------------------------------------------


def test_a_tabulating_solve_returns_the_table_after_the_history():
    hist, table, stats = tabulate(A, return_stats=True)
    assert isinstance(table, Table)
    np.testing.assert_allclose(
        np.asarray(hist)[:, :, 0], np.exp(-A[:, None] * T_SPAN), atol=1e-7
    )
    assert table.nodes.shape == (len(A), CAPACITY, 5)
    assert table.n_quantities == 2
    count = np.asarray(table.count)
    assert count.shape == (len(A),)
    # a node where the solve starts and one at the end of every accepted step
    steps = np.asarray(stats["loop_steps"]) - np.asarray(stats["rejected_steps"])
    np.testing.assert_array_equal(count, steps + 1)


def test_the_nodes_hold_the_quantities_and_their_rates(table):
    times, values, rates = (
        np.asarray(x) for x in (table.times, table.values, table.rates)
    )
    assert times.shape == (len(A), CAPACITY)
    assert values.shape == rates.shape == (len(A), CAPACITY, 2)
    for a, n, t, q, dq in zip(A, np.asarray(table.count), times, values, rates):
        assert 3 <= n < CAPACITY
        assert t[0] == T_SPAN[0] and t[n - 1] == T_END
        assert (np.diff(t[:n]) > 0.0).all()
        b = np.exp(-a * t[:n])
        np.testing.assert_allclose(q[:n, 0], b, atol=1e-7)
        np.testing.assert_allclose(q[:n, 1], b * b, atol=1e-7)
        np.testing.assert_allclose(dq[:n, 0], -a * b, atol=1e-7)
        np.testing.assert_allclose(dq[:n, 1], -2.0 * a * b * b, atol=1e-7)
        # the places past the last node repeat its values, with no slope, later
        assert (t[n:] > T_END).all()
        np.testing.assert_array_equal(q[n:], np.broadcast_to(q[n - 1], q[n:].shape))
        np.testing.assert_array_equal(dq[n:], 0.0)


def test_the_table_evaluates_its_cubic(table):
    t = np.linspace(0.0, T_END, 33)
    out = np.asarray(table(t))
    assert out.shape == (len(A), 33, 2)
    b = np.exp(-A[:, None] * t)
    np.testing.assert_allclose(out[:, :, 0], b, atol=1e-6)
    np.testing.assert_allclose(out[:, :, 1], b * b, atol=1e-6)
    assert np.asarray(table(0.5)).shape == (len(A), 1, 2)
    # at a node the cubic returns the node
    node = np.asarray(table.times)[0, 3]
    np.testing.assert_allclose(
        np.asarray(table(node))[0, 0], np.asarray(table.values)[0, 3], rtol=1e-13
    )


def test_max_spacing_puts_nodes_inside_long_steps():
    """Neighbouring nodes lie at most ``max_spacing |t|`` apart, and the steps stay the solve's own.

    The spacing is a share of ``|t|``, so the solve starts away from 0.
    """
    t_span = np.linspace(1.0, 3.0, 5)
    spacing = 0.02

    def nodes(max_spacing):
        _, table, stats = modax.solve(
            background,
            jnp.array([1.0]),
            t_span,
            jnp.array([[0.5]]),
            tabulate=Tabulate(quantities, capacity=CAPACITY, max_spacing=max_spacing),
            rtol=1e-6,
            atol=1e-9,
            return_stats=True,
        )
        n = int(table.count[0])
        steps = int(stats["loop_steps"][0]) - int(stats["rejected_steps"][0])
        return table, n, steps

    free, n_free, free_steps = nodes(0.0)
    table, n, steps = nodes(spacing)
    # the same steps, with nodes inside the long ones
    assert steps == free_steps and n_free == free_steps + 1
    assert n > steps + 1
    t = np.asarray(table.times)[0, :n]
    assert t[0] == t_span[0] and t[-1] == t_span[-1]
    assert (np.diff(t) > 0.0).all()
    assert (np.diff(t) <= spacing * t[:-1] * (1.0 + 1e-12)).all()
    assert (np.diff(np.asarray(free.times)[0, :n_free]) > spacing * 3.0).any()
    # the nodes at the steps' ends are still there
    assert np.isin(np.asarray(free.times)[0, :n_free], t).all()
    # the nodes inside a step hold the solution to the solve's tolerance
    b = np.exp(-0.5 * (t - 1.0))
    values, rates = np.asarray(table.values)[0, :n], np.asarray(table.rates)[0, :n]
    np.testing.assert_allclose(values[:, 0], b, rtol=5e-6)
    np.testing.assert_allclose(values[:, 1], b * b, rtol=5e-6)
    np.testing.assert_allclose(rates[:, 0], -0.5 * b, rtol=5e-6)
    # and the cubic between closer nodes is the more accurate one
    between = np.linspace(1.0, 3.0, 201)
    exact = np.exp(-0.5 * (between - 1.0))

    def cubic_error(tab):
        return np.abs(np.asarray(tab(between))[0, :, 0] - exact).max()

    assert cubic_error(table) < 5e-6
    assert cubic_error(table) < 0.1 * cubic_error(free)


def test_a_row_that_overflows_ends_in_nan():
    """The first background fits 96 nodes, the stiffer two do not."""
    _, table = tabulate(A, capacity=96)
    count = np.asarray(table.count)
    values = np.asarray(table.values)
    assert count[0] < 96 and np.isfinite(values[0]).all()
    for r in (1, 2):
        assert count[r] == 96
        assert np.isnan(values[r, count[r] - 1]).all()
        assert np.asarray(table.times)[r, count[r] - 1] == T_END
        assert np.isnan(np.asarray(table(T_END))[r]).all()
    # a reader of the row that fits is not affected by the others
    hist = np.asarray(read(table, K[:1], input_rows=np.array([0])))
    np.testing.assert_allclose(hist, exact_reader(A[:1], K[:1], T_SPAN), atol=1e-6)


# --- reading a table --------------------------------------------------------------------


def test_readers_share_rows_of_the_table(table):
    rows = np.repeat(np.arange(len(A)), len(K))
    a, k = A[rows], np.tile(K, len(A))
    hist, kept = read(table, k, input_rows=rows, save_hook=hook)
    exact = exact_reader(a, k, T_SPAN)
    b = np.exp(-a[:, None] * T_SPAN)
    np.testing.assert_allclose(np.asarray(hist), exact, atol=1e-6)
    np.testing.assert_allclose(np.asarray(kept)[:, :, 0], exact[:, :, 0] + b, atol=1e-6)
    np.testing.assert_allclose(np.asarray(kept)[:, :, 1], b * b, atol=1e-6)
    # the rows in another order
    order = np.array([5, 0, 3, 1, 4, 2])
    shuffled = read(table, k[order], input_rows=rows[order])
    np.testing.assert_allclose(np.asarray(shuffled), exact[order], atol=1e-6)


def test_without_rows_trajectory_i_reads_row_i(table):
    k = np.array([0.3, 3.0, 5.0])
    hist = read(table, k)
    np.testing.assert_allclose(np.asarray(hist), exact_reader(A, k, T_SPAN), atol=1e-6)


def test_every_trajectory_reads_the_row_of_a_table_of_one():
    table = tabulate(A[1:2])[1]
    k = np.array([0.3, 3.0, 5.0, 7.0])
    hist = read(table, k)
    np.testing.assert_allclose(
        np.asarray(hist), exact_reader(np.full(4, A[1]), k, T_SPAN), atol=1e-6
    )


def test_a_reader_covers_part_of_the_tables_range(table):
    """The table reaches from the reader's first save time to its last, and may reach further."""
    t_span = np.linspace(0.5, 1.5, 5)
    k = np.array([0.3, 3.0, 5.0])
    hist = np.asarray(read(table, k, t_span=t_span))
    a, kk, t = A[:, None], k[:, None], t_span[None, :]
    # y0' = -k y0 + exp(-a t) from y0(0.5) = 0
    exact = (np.exp(-a * t) - np.exp(-a * 0.5 - kk * (t - 0.5))) / (kk - a)
    np.testing.assert_allclose(hist[:, :, 0], exact, atol=1e-6)


@pytest.mark.parametrize("method", [Tsit5(), Auto()], ids=["tsit5", "auto"])
def test_explicit_and_switching_readers(method, table):
    k = np.array([0.3, 3.0, 5.0])
    hist, kept = read(table, k, method=method, save_hook=hook)
    exact = exact_reader(A, k, T_SPAN)
    np.testing.assert_allclose(np.asarray(hist), exact, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(kept)[:, :, 0],
        exact[:, :, 0] + np.exp(-A[:, None] * T_SPAN),
        atol=1e-6,
    )


def frozen_reader(y, t, p, u):
    """``reader`` with its second state frozen from the switch time ``p[1]`` on."""
    on = 0.5 - 0.5 * math.copysign(1.0, t - p[1])
    return (-p[0] * y[0] + u[0], on * (u[1] - y[1]))


def frozen_wish(y, t, p, u):
    return 0.5 + 0.5 * math.copysign(1.0, t - p[1])


def test_a_reader_takes_regimes(table):
    """A warp of readers that holds a state still, against the same readers stepped in full."""
    n = 40
    params = jnp.asarray(
        np.stack([np.linspace(0.3, 5.0, n), np.linspace(0.4, 2.5, n), np.zeros(n)], 1)
    )
    kw = dict(
        inputs=table,
        input_rows=np.arange(n) % len(A),
        sparsity=np.eye(2, dtype=bool),
        method=Rodas5P(lu_precision="fp64"),
        rtol=1e-10,
        atol=1e-12,
    )
    full_steps = np.asarray(
        modax.solve(frozen_reader, jnp.zeros(2), T_SPAN, params, **kw)
    )
    masked = np.asarray(
        modax.solve(
            frozen_reader,
            jnp.zeros(2),
            T_SPAN,
            params,
            regimes=Regimes(2, frozen_wish, ((1,),)),
            **kw,
        )
    )
    assert np.isfinite(full_steps).all()
    assert np.abs(masked - full_steps).max() < 1e-8


# --- derivatives through the pair -------------------------------------------------------

K3 = jnp.array([0.3, 3.0, 5.0])
THETA = jnp.array([1.0, 1.1])


def pair(theta, **kw):
    """``theta = (a, scale)``: one background, read by three readers of rates ``scale * K3``.

    Returns the readers' first state and the hook's first quantity at the end.
    """
    a, scale = theta[0], theta[1]
    _, table = modax.solve(
        background,
        jnp.array([1.0]),
        T_SPAN,
        jnp.stack([a])[None, :],
        tabulate=Tabulate(quantities, capacity=2048),
        **TOL,
    )
    hist, kept = modax.solve(
        reader,
        jnp.zeros(2),
        T_SPAN,
        (scale * K3)[:, None],
        inputs=table,
        save_hook=hook,
        **TOL,
        **kw,
    )
    return hist[:, -1, 0], kept[:, -1, 0]


def exact_pair(theta):
    a, k = theta[0], theta[1] * K3
    y = (jnp.exp(-a * T_END) - jnp.exp(-k * T_END)) / (k - a)
    return y, y + jnp.exp(-a * T_END)


def first(theta):
    return pair(theta)[0]


@pytest.fixture(scope="module")
def exact_jacobian():
    return tuple(np.asarray(j) for j in jax.jacfwd(exact_pair)(THETA))


def test_jvp_passes_through_the_table(exact_jacobian):
    direction = jnp.array([1.0, 0.5])
    primal, tangent = jax.jvp(pair, (THETA,), (direction,))
    for out, ref in zip(primal, exact_pair(THETA)):
        np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=1e-6)
    for out, ref in zip(tangent, exact_jacobian):
        np.testing.assert_allclose(
            np.asarray(out), ref @ np.asarray(direction), atol=1e-6
        )


def test_jacfwd_passes_through_the_table(exact_jacobian):
    jacobian = jax.jacfwd(pair)(THETA)
    for out, ref in zip(jacobian, exact_jacobian):
        np.testing.assert_allclose(np.asarray(out), ref, atol=1e-6)


def test_the_readers_directions_spread_over_threads(exact_jacobian):
    jacobian = jax.jacfwd(lambda theta: pair(theta, max_directions_per_thread=1))(THETA)
    for out, ref in zip(jacobian, exact_jacobian):
        np.testing.assert_allclose(np.asarray(out), ref, atol=1e-6)


def test_jit_wraps_the_derivative(exact_jacobian):
    jacobian = jax.jit(jax.jacfwd(pair))(THETA)
    for out, ref in zip(jacobian, exact_jacobian):
        np.testing.assert_allclose(np.asarray(out), ref, atol=1e-6)


def test_vmap_maps_the_derivative_over_backgrounds():
    thetas = jnp.array([[1.0, 1.1], [0.7, 1.3], [1.5, 0.8]])
    jacobian = jax.vmap(jax.jacfwd(pair))(thetas)
    exact = jax.vmap(jax.jacfwd(exact_pair))(thetas)
    for out, ref in zip(jacobian, exact):
        assert out.shape == (3, 3, 2)
        np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=1e-6)


def test_vmap_maps_the_pair_over_backgrounds():
    """Under a plain ``vmap`` each mapped solve is one trajectory: a background and its reader."""

    def one(theta):
        a, k = theta[0], theta[1] * K3[0]
        _, table = modax.solve(
            background,
            jnp.array([1.0]),
            T_SPAN,
            jnp.stack([a]),
            tabulate=Tabulate(quantities, capacity=2048),
            **TOL,
        )
        hist = modax.solve(
            reader, jnp.zeros(2), T_SPAN, jnp.stack([k]), inputs=table, **TOL
        )
        return hist[0, -1, 0]

    thetas = jnp.array([[1.0, 1.1], [0.7, 1.3], [1.5, 0.8]])
    out = jax.vmap(one)(thetas)
    exact = jax.vmap(lambda theta: exact_pair(theta)[0][0])(thetas)
    np.testing.assert_allclose(np.asarray(out), np.asarray(exact), atol=1e-6)


def test_reverse_mode_through_a_table_is_refused():
    with pytest.raises(NotImplementedError, match="by_forward_mode"):
        jax.grad(lambda theta: first(theta).sum())(THETA)


def test_by_forward_mode_gives_reverse_mode_the_jacobian(exact_jacobian):
    wrapped = modax.by_forward_mode(first)
    gradient = jax.grad(lambda theta: wrapped(theta).sum())(THETA)
    np.testing.assert_allclose(
        np.asarray(gradient), exact_jacobian[0].sum(axis=0), atol=1e-6
    )
    # forward mode passes through the wrapper unchanged
    direction = jnp.array([1.0, 0.5])
    _, tangent = jax.jvp(wrapped, (THETA,), (direction,))
    np.testing.assert_allclose(
        np.asarray(tangent), exact_jacobian[0] @ np.asarray(direction), atol=1e-6
    )


# --- what solve refuses -----------------------------------------------------------------


def plain_hook(y, t, p):
    return (y[0],)


@pytest.mark.parametrize(
    "extra",
    [
        dict(method=Tsit5()),
        dict(method=Auto()),
        dict(regimes=Regimes(0, lambda y, t, p: 0.0, ((0,),))),
    ],
    ids=["tsit5", "auto", "regimes"],
)
def test_tabulate_takes_rodas5p_without_regimes(extra):
    with pytest.raises(ValueError, match="tabulate takes Rodas5P"):
        modax.solve(
            background,
            jnp.array([1.0]),
            T_SPAN,
            jnp.array([[1.0]]),
            tabulate=Tabulate(quantities),
            **extra,
        )


def test_a_solve_does_not_tabulate_what_it_reads(table):
    with pytest.raises(ValueError, match="tabulate takes Rodas5P"):
        modax.solve(
            reader,
            jnp.zeros(2),
            T_SPAN,
            jnp.array([[1.0]]),
            inputs=table,
            tabulate=Tabulate(quantities),
        )


def test_a_solve_keeps_a_hooks_quantities_or_a_table():
    with pytest.raises(ValueError, match="not both"):
        modax.solve(
            background,
            jnp.array([1.0]),
            T_SPAN,
            jnp.array([[1.0]]),
            tabulate=Tabulate(quantities),
            save_hook=plain_hook,
        )


def test_a_table_holds_at_least_three_nodes():
    with pytest.raises(ValueError, match="at least three nodes"):
        Tabulate(quantities, capacity=2)


@pytest.mark.parametrize(
    "rows",
    [[0, 1, 3], [-1, 0, 1], [[0, 1, 2]]],
    ids=["past-the-end", "negative", "two-dimensional"],
)
def test_input_rows_name_rows_of_the_table(rows, table):
    with pytest.raises(ValueError, match="input_rows"):
        read(table, np.array([0.3, 3.0, 5.0]), input_rows=np.asarray(rows))
