"""Systems in one solve: ``modax.solve([Block(...), ...], ...)``, each reading the blocks it names."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import modax
from modax import Block, Tsit5

jax.config.update("jax_enable_x64", True)
from modax._target import cuda  # noqa: E402

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

T_SPAN = jnp.linspace(0.0, 2.0, 5)
TOL = dict(rtol=1e-8, atol=1e-10)
A = jnp.array([0.4, 1.5, 2.0])[:, None]  # the upstream's decay rates, (R, 1)
K = jnp.array([0.3, 3.0])[:, None, None]  # the readers' own rates, (K, 1, 1)
C = jnp.array(0.7)


def upstream(y, t, p):
    """``b' = -a b``, so ``b = exp(-a t)`` from ``b(0) = 1``; ``p = (a, c, k)``."""
    return (-p[0] * y[0],)


def quantities(y, t, p):
    """What the upstream keeps, and so what its readers read: ``(b, b^2)``."""
    return (y[0], y[0] * y[0])


def reader(y, t, p, u):
    """``z0' = -(k + a) z0 + c b`` and ``z1' = b^2 - z1``, both from 0."""
    return (-(p[2] + p[0]) * y[0] + p[1] * u[0], u[1] - y[1])


def reader_hook(y, t, p, u):
    return (y[0] + u[0], u[1])


def last(y, t, p, u):
    """``w' = z0 - w`` from 0, reading the reader's state ``(z0, z1)``."""
    return (u[0] - y[0],)


def both(y, t, p, u):
    """``w' = z0 + b - w`` from 0, reading the upstream's ``(b, b^2)`` and the reader's ``(z0, z1)``."""
    return (u[2] + u[0] - y[0],)


def blocks(**reader_options):
    up = Block(upstream, save_hook=quantities)
    return [up, Block(reader, reads=up, **reader_options)]


def solve(a=A, k=K, c=C, blocks_=None, y0=None, **kw):
    params = {"a": a, "k": k, "c": c}
    return modax.solve(
        blocks() if blocks_ is None else blocks_,
        # the upstream's ensemble: a's rows
        (jnp.ones_like(a), jnp.zeros((2,))) if y0 is None else y0,
        T_SPAN,
        params,
        **TOL,
        **kw,
    )


def broadcast(a, k):
    a = a.reshape(1, -1, 1)
    k = k.reshape(-1, 1, 1)
    return jnp.broadcast_arrays(a, k)


def exact(a=A, k=K, c=C):
    """The reader's two states, ``(K, R, n_save, 2)``."""
    t = T_SPAN
    a, k = broadcast(a, k)
    z0 = c * (jnp.exp(-a * t) - jnp.exp(-(k + a) * t)) / k
    z1 = (jnp.exp(-2.0 * a * t) - jnp.exp(-t)) / (1.0 - 2.0 * a)
    return jnp.stack([z0, z1], axis=-1)


def exact_last(a=A, k=K, c=C, plus_b=False):
    """``w``, ``(K, R, n_save, 1)``, reading ``z0`` (and ``b`` with ``plus_b``)."""
    t = T_SPAN
    a, k = broadcast(a, k)
    w = (c / k) * (
        (jnp.exp(-a * t) - jnp.exp(-t)) / (1.0 - a)
        - (jnp.exp(-(k + a) * t) - jnp.exp(-t)) / (1.0 - k - a)
    )
    if plus_b:
        w = w + (jnp.exp(-a * t) - jnp.exp(-t)) / (1.0 - a)
    return w[..., None]


def test_the_reader_reads_the_upstream_between_its_steps():
    (up, kept), rd = solve()
    assert up.shape == (3, 5, 1) and rd.shape == (2, 3, 5, 2)
    # the CPU target's steps differ in the last digits, and one value sits at 1.2e-7
    atol = 1e-7 if modax.target == "cuda" else 2e-7
    np.testing.assert_allclose(up[:, :, 0], jnp.exp(-A * T_SPAN), atol=atol)
    np.testing.assert_allclose(kept[..., 1], up[..., 0] ** 2, rtol=1e-12)
    # the cubic through the upstream's own steps, with exact slopes, is the reader's input
    np.testing.assert_allclose(rd, exact(), atol=5e-6)


def test_one_upstream_row_and_one_reader():
    """One trajectory each: a parameter of shape ``(1, 1, 1)`` against the upstream's batch ``(1,)``."""
    a, k = A[:1], K[:1]
    (up, kept), rd = solve(a=a, k=k)
    assert up.shape == (1, 5, 1) and rd.shape == (1, 1, 5, 2)
    np.testing.assert_allclose(rd, exact(a=a, k=k), atol=5e-6)


def test_blocks_refuse_fewer_than_one_direction_a_thread():
    with pytest.raises(ValueError, match="max_directions_per_thread"):
        solve(max_directions_per_thread=0)


def test_a_block_without_a_hook_publishes_its_state():
    up = Block(upstream)
    (b, z) = solve(
        blocks_=[up, Block(lambda y, t, p, u: (p[1] * u[0] - y[0],), reads=up)],
        y0=(jnp.ones_like(A), jnp.zeros((1,))),
    )
    # z' = c b - z from 0: c (e^{-at} - e^{-t}) / (1 - a)
    a = jnp.broadcast_to(A.reshape(1, -1, 1), (2, 3, 1))
    expected = C * (jnp.exp(-a * T_SPAN) - jnp.exp(-T_SPAN)) / (1.0 - a)
    np.testing.assert_allclose(z[..., 0], expected, atol=5e-6)


def coarse_upstream(node_times=None, save_ends=False):
    """The upstream with its error counting for little, so it steps far, and the reader."""
    up = Block(
        upstream, save_hook=quantities, node_times=node_times, save_ends=save_ends
    )
    return [up, Block(reader, reads=up)]


COARSE = dict(error_weights=(jnp.full((1,), 1e-4), None))


def test_node_times_densify_what_the_reader_reads():
    """Nodes from the upstream's continuous extension serve the reader between its long steps."""
    _, alone = solve(blocks_=coarse_upstream(), **COARSE)
    _, dense = solve(blocks_=coarse_upstream(np.linspace(0.0, 2.0, 81)), **COARSE)
    alone, dense = np.max(np.abs(alone - exact())), np.max(np.abs(dense - exact()))
    assert dense < alone / 10, (alone, dense)


def test_save_ends_keeps_the_first_and_last_saves():
    (b, kept), rd = solve(blocks_=coarse_upstream(save_ends=True))
    ends = T_SPAN[jnp.array([0, -1])]
    assert b.shape == (3, 2, 1) and kept.shape == (3, 2, 2)
    np.testing.assert_allclose(b[:, :, 0], jnp.exp(-A * ends), atol=1e-7)
    # the reader reads the nodes, not the saves
    np.testing.assert_allclose(rd, exact(), atol=5e-6)


def first_state(y, t, p, u):
    return (y[0] + u[0],)


def second_state(y, t, p, u):
    return (y[1],)


def kept_by(hook, **options):
    up = Block(upstream, save_hook=quantities)
    rd = Block(reader, reads=up, save_hook=hook, save_history=False, **options)
    _, (_, values) = solve(blocks_=[up, rd])
    return values


def test_save_states_evaluate_what_the_hook_reads():
    every = kept_by(first_state)
    np.testing.assert_allclose(
        kept_by(first_state, save_states=[0]), every, rtol=1e-12, atol=1e-14
    )
    # a state the hook reads but save_states leaves out is NaN, from the first save on
    assert np.all(np.isnan(kept_by(second_state, save_states=[0])))


@pytest.mark.parametrize("states", [[], [2], [-1]])
def test_save_states_must_name_states(states):
    with pytest.raises(ValueError):
        kept_by(first_state, save_states=states)


def test_node_times_need_one_launch(monkeypatch):
    from modax import _blocks

    monkeypatch.setattr(_blocks, "CONCURRENT", False)
    with pytest.raises(NotImplementedError):
        solve(blocks_=coarse_upstream(np.linspace(0.0, 2.0, 9)))


def test_one_launch_matches_one_per_block(monkeypatch):
    from modax import _blocks

    together = jax.tree_util.tree_leaves(solve())
    monkeypatch.setattr(_blocks, "CONCURRENT", False)
    apart = jax.tree_util.tree_leaves(solve())
    for x, y in zip(together, apart):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-14)


def test_hooks_and_stats_come_back_per_block():
    up = Block(upstream, save_hook=quantities)
    (b, kept_up, stats_up), (rd, kept_rd, stats_rd) = solve(
        blocks_=[up, Block(reader, reads=up, save_hook=reader_hook)],
        return_stats=True,
    )
    np.testing.assert_allclose(kept_up[..., 0], b[..., 0], rtol=1e-12)
    first = np.broadcast_to(b[None, :, :, 0], rd.shape[:-1])
    np.testing.assert_allclose(kept_rd[..., 0], rd[..., 0] + first, atol=5e-6)
    np.testing.assert_allclose(kept_rd[..., 1], first**2, atol=5e-6)
    assert stats_up["accepted_steps"].shape == (3,)
    assert stats_rd["accepted_steps"].shape == (2, 3)


def test_a_tsit5_reader():
    _, rd = solve(blocks_=blocks(method=Tsit5()))
    np.testing.assert_allclose(rd, exact(), atol=5e-6)


def chain():
    """upstream -> reader -> last, the reader holding the readers' axis in its y0."""
    up = Block(upstream, save_hook=quantities)
    middle = Block(reader, reads=up)
    return [up, middle, Block(last, reads=middle)], (
        jnp.ones_like(A),
        jnp.zeros((2, 3, 2)),
        jnp.zeros((1,)),
    )


def test_a_chain_of_three():
    blocks_, y0 = chain()
    _, z, w = solve(blocks_=blocks_, y0=y0)
    np.testing.assert_allclose(z, exact(), atol=5e-6)
    np.testing.assert_allclose(w, exact_last(), atol=5e-6)


def test_fan_in_and_out():
    # the last block reads the upstream and the reader, and both read the upstream
    up = Block(upstream, save_hook=quantities)
    middle = Block(reader, reads=up)
    end = Block(both, reads=(up, middle))
    # listed out of order: the solve puts every block after those it reads
    _, w, z = solve(
        blocks_=[up, end, middle],
        y0=(jnp.ones_like(A), jnp.zeros((1,)), jnp.zeros((2, 3, 2))),
    )
    np.testing.assert_allclose(z, exact(), atol=5e-6)
    np.testing.assert_allclose(w, exact_last(plus_b=True), atol=5e-6)


def total(a, k, c, **kw):
    return jnp.sum(solve(a, k, c, **kw)[1] ** 2)


def total_exact(a, k, c):
    return jnp.sum(exact(a, k, c) ** 2)


def test_forward_mode_through_the_outputs_and_the_shared_parameter():
    # a moves the upstream and the reader's own row; k and c the reader alone
    for tangent in ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0), (0.3, -0.5, 2.0)):
        dirs = (
            jnp.full_like(A, tangent[0]),
            jnp.full_like(K, tangent[1]),
            jnp.asarray(tangent[2]),
        )
        _, along = jax.jvp(total, (A, K, C), dirs)
        _, expected = jax.jvp(total_exact, (A, K, C), dirs)
        np.testing.assert_allclose(along, expected, rtol=2e-5)


def test_jacfwd_and_grad_agree_with_the_closed_form():
    expected = jax.grad(total_exact, argnums=(0, 1, 2))(A, K, C)
    forward = jax.jacfwd(total, argnums=(0, 1, 2))(A, K, C)
    reverse = jax.grad(total, argnums=(0, 1, 2))(A, K, C)
    for f, r, e in zip(forward, reverse, expected):
        np.testing.assert_allclose(f, e, rtol=2e-5)
        np.testing.assert_allclose(r, e, rtol=2e-5)


def test_grad_through_a_chain_of_three():
    blocks_, y0 = chain()

    def end(a, k, c):
        return jnp.sum(solve(a, k, c, blocks_=blocks_, y0=y0)[2] ** 2)

    def end_exact(a, k, c):
        return jnp.sum(exact_last(a, k, c) ** 2)

    expected = jax.grad(end_exact, argnums=(0, 1, 2))(A, K, C)
    reverse = jax.grad(end, argnums=(0, 1, 2))(A, K, C)
    forward = jax.jacfwd(end, argnums=(0, 1, 2))(A, K, C)
    for f, r, e in zip(forward, reverse, expected):
        np.testing.assert_allclose(f, e, rtol=2e-5)
        np.testing.assert_allclose(r, e, rtol=2e-5)


def test_directions_split_over_threads():
    expected = jax.grad(total_exact, argnums=(0, 1, 2))(A, K, C)
    split = jax.grad(
        lambda a, k, c: total(a, k, c, max_directions_per_thread=1), argnums=(0, 1, 2)
    )(A, K, C)
    for s, e in zip(split, expected):
        np.testing.assert_allclose(s, e, rtol=2e-5)


def test_an_upstream_out_of_nodes_stops_its_readers():
    up = Block(upstream, save_hook=quantities, max_nodes=4)
    _, rd = solve(blocks_=[up, Block(reader, reads=up)])
    assert np.all(np.isnan(np.asarray(rd[:, :, -1])))


def reads_k(y, t, p):
    """An upstream that reads the readers' own rate, ``k``, which it cannot hold."""
    return (-p[2] * y[0],)


def test_an_upstream_reading_a_readers_parameter_reads_nan():
    # every step of the upstream fails, so it never reaches its end, and its readers
    # stop where its nodes do
    up = Block(reads_k, save_hook=quantities)
    (_, _, stats), _ = solve(
        blocks_=[up, Block(reader, reads=up)], return_stats=True, max_steps=200
    )
    assert np.all(np.asarray(stats["accepted_steps"]) == 0)
    up = Block(reads_k, save_hook=quantities)
    _, rd = solve(blocks_=[up, Block(reader, reads=up)], max_steps=200)
    assert np.all(np.isnan(np.asarray(rd[:, :, -1])))


def test_the_arguments_are_checked():
    up = Block(upstream)
    with pytest.raises(ValueError, match="not in the solve"):
        solve(blocks_=[Block(reader, reads=up)], y0=(jnp.zeros(2),))
    a = Block(upstream)
    b = Block(reader, reads=a)
    object.__setattr__(a, "reads", b)  # a loop
    with pytest.raises(ValueError, match="loop"):
        solve(blocks_=[a, b])
    with pytest.raises(ValueError, match="one y0 per block"):
        solve(y0=(jnp.ones_like(A),))
    with pytest.raises(ValueError, match="each modax.Block"):
        solve(method=Tsit5())


def test_vmap_puts_the_mapped_solves_in_one_launch():
    c = jnp.array([0.7, -1.2])
    mapped = jax.vmap(lambda c: solve(c=c)[1])(c)
    for row, value in enumerate(c):
        np.testing.assert_allclose(mapped[row], solve(c=value)[1], rtol=1e-12)


def test_vmap_of_jacfwd():
    a = jnp.array([[[0.4]], [[2.0]]])  # two batches of one upstream row each
    jac = jax.vmap(
        jax.jacfwd(lambda a, c: total(a, K, c), argnums=(0, 1)), in_axes=(0, None)
    )(a, C)
    for row in range(2):
        expected = jax.grad(total_exact, argnums=(0, 2))(a[row], K, C)
        np.testing.assert_allclose(jac[0][row], expected[0], rtol=2e-5)
        np.testing.assert_allclose(jac[1][row], expected[1], rtol=2e-5)
