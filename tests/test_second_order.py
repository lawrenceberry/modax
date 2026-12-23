"""Second derivatives through a solve: ``jax.hessian`` and ``jax.jacfwd`` of ``jax.jacfwd``.

A directional launch takes its directions as data, so its derivative is one
more launch, which integrates another direction and, for every pair of an
inner and an outer direction, the second-order column ``h' = J_y h + D2 f
[u_a, u_b] + J_p ddp``. These tests check that launch against closed forms:
the columns themselves, the rule under each composition of transforms, the
split over threads, and the same through a graph of blocks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import modax
from modax import Block, Rodas5P, Tsit5, solve
from modax._jax_common import (
    fold_pairs,
    second_order_pairs,
    second_order_width,
    unfold_outer,
)
from modax._sensitivity import SensitivitySpec
from modax._target import cuda

jax.config.update("jax_enable_x64", True)

requires_cuda = pytest.mark.skipif(
    not cuda.is_available(), reason="needs a device or the CPU target"
)

T_SPAN = jnp.linspace(0.0, 2.0, 5)
TOL = dict(rtol=1e-10, atol=1e-10)
THETA = jnp.asarray([1.3, 0.7, 0.9, 0.45])  # y(0), z(0), sqrt(a), b
FP64 = Rodas5P(lu_precision="fp64")


# --- systems ---------------------------------------------------------------
# y' = -a y^2 and z' = b y z, whose third derivatives do not vanish, with
# y = y0 / g, z = z0 g^(b / a) and g = 1 + a y0 t. The parameters enter as
# a = theta_2^2, so a derivative carries second-order seeds too.


def pair(y, t, p):
    return (-p[0] * y[0] * y[0], p[1] * y[0] * y[1])


def kept(y, t, p):
    return (y[0] * y[1] * p[0], y[1] * y[1])


def timed_pair(y, t, p):
    """The same with the rates times ``t``, so ``g = 1 + a y0 t^2 / 2``."""
    return (-p[0] * t * y[0] * y[0], p[1] * t * y[0] * y[1])


def exact(theta, timed=False, rate=1.0):
    y0, z0, a, b = theta[0], theta[1], theta[2] ** 2, rate * theta[3]
    g = 1.0 + a * y0 * (0.5 * T_SPAN**2 if timed else T_SPAN)
    y, z = y0 / g, z0 * g ** (b / a)
    return jnp.stack([y, z, y * z * a, z * z], axis=-1)


def model(theta, rhs=pair, **kwargs):
    """The states and the kept quantities, ``(n_save, 4)``."""
    params = jnp.stack([theta[2] ** 2, theta[3]])
    hist, q = solve(rhs, theta[:2], T_SPAN, params, save_hook=kept, **TOL, **kwargs)
    return jnp.concatenate([hist[0], q[0]], axis=-1)


# --- the layout, on the host -------------------------------------------------


def test_a_spec_lays_its_pairs_after_its_directions():
    spec = SensitivitySpec(3, 2, 2, pairs=((0, 1), (1, 1)))
    assert spec.n_sens == 4
    assert spec.n_aug == 3 * 5
    assert spec.row_width == 2 * 5
    assert spec.direction_offset(3) == 8
    with pytest.raises(ValueError, match="names a direction outside"):
        SensitivitySpec(3, 2, 2, pairs=((0, 2),))


def test_the_pairs_of_a_derivative_are_inner_major():
    assert second_order_pairs(2, 3) == ((0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4))


def test_a_thread_of_a_second_order_launch_stays_within_the_cap():
    """``w`` inner columns, one outer and ``w`` pairs: ``2 w + 1`` columns."""
    assert [second_order_width(cap, 10) for cap in (1, 2, 3, 4, 5, 21, 99)] == [
        1,
        1,
        1,
        1,
        2,
        10,
        10,
    ]


def test_folding_seeds_under_a_vmap_keeps_each_pair():
    """A mapped axis multiplies the inner or the outer directions, axis-major."""
    axis, n_in, n_out, k = 3, 2, 4, 5
    seeds = jnp.arange(axis * n_in * n_out * k, dtype=float).reshape(
        axis, n_in, n_out, k
    )
    inner = fold_pairs(seeds, True, axis, outer=False)
    assert inner.shape == (axis * n_in, n_out, k)
    np.testing.assert_array_equal(inner[1 * n_in + 1], seeds[1, 1])
    outer = fold_pairs(seeds, True, axis, outer=True)
    assert outer.shape == (n_in, axis * n_out, k)
    np.testing.assert_array_equal(outer[1, 2 * n_out + 3], seeds[2, 1, 3])
    # and a launch's output along folded outer directions comes back mapped
    out = jnp.moveaxis(seeds, 0, 1).reshape(1, 1, n_in, axis * n_out, k)
    np.testing.assert_array_equal(unfold_outer(out, axis, n_out)[:, 0, 0], seeds)
    shared = fold_pairs(seeds[0], False, axis, outer=True)
    np.testing.assert_array_equal(shared[:, n_out:], shared[:, :-n_out])


# --- one system ----------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize(
    "method", [pytest.param(FP64, id="rodas5P"), pytest.param(Tsit5(), id="tsit5")]
)
def test_hessian_matches_the_closed_form(method):
    """States and kept quantities alike, with every direction in the trajectory's thread."""

    def at(x):
        return jnp.concatenate([x[:1], THETA[1:2], x[1:], THETA[3:]])

    x = THETA[jnp.array([0, 2])]
    h = jax.hessian(lambda x: model(at(x), method=method))(x)
    np.testing.assert_allclose(h, jax.hessian(lambda x: exact(at(x)))(x), atol=1e-7)


@requires_cuda
@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(jax.hessian, id="forward_over_reverse"),
        pytest.param(lambda f: jax.jacfwd(jax.jacfwd(f)), id="forward_over_forward"),
        pytest.param(lambda f: jax.jit(jax.hessian(f)), id="jit"),
    ],
)
@pytest.mark.parametrize("per_thread", [1, 5])
def test_hessian_split_over_threads(transform, per_thread):
    """A thread holds a group of inner directions, one outer and their pairs: 3 columns, or 5."""
    h = transform(
        lambda th: model(th, method=FP64, max_directions_per_thread=per_thread)
    )(THETA)
    np.testing.assert_allclose(h, jax.hessian(exact)(THETA), atol=1e-7)


@requires_cuda
def test_hessian_of_a_right_hand_side_that_depends_on_time():
    """The second-order rows' ``dF/dt`` is a third-order sweep along the time direction."""
    h = jax.hessian(
        lambda th: model(th, timed_pair, method=FP64, max_directions_per_thread=3)
    )(THETA)
    expected = jax.hessian(lambda th: exact(th, timed=True))(THETA)
    np.testing.assert_allclose(h, expected, atol=1e-7)


@requires_cuda
def test_hessian_vector_product_costs_one_outer_direction():
    v = jnp.asarray([0.3, -0.2, 0.5, 1.0])

    def gradient(th):
        return jax.jacfwd(lambda x: model(x, method=FP64, max_directions_per_thread=3))(
            th
        )

    _, hv = jax.jvp(gradient, (THETA,), (v,))
    np.testing.assert_allclose(hv, jax.hessian(exact)(THETA) @ v, atol=1e-7)


@requires_cuda
def test_hessians_of_an_ensemble_under_vmap():
    thetas = THETA[None] * jnp.asarray([[1.0], [1.1], [0.9]])
    h = jax.vmap(
        jax.hessian(lambda th: model(th, method=FP64, max_directions_per_thread=3))
    )(thetas)
    np.testing.assert_allclose(h, jax.vmap(jax.hessian(exact))(thetas), atol=1e-7)


@requires_cuda
def test_reverse_mode_over_a_derivative_raises():
    with pytest.raises(NotImplementedError, match="forward mode"):
        jax.jacrev(jax.jacfwd(lambda th: model(th, max_directions_per_thread=3)))(THETA)


# --- blocks ----------------------------------------------------------------------
# The same system as two blocks: the reader takes y and y^2 from the upstream's
# nodes, so its second-order columns read the second-order tangents the upstream
# publishes, with their slopes.


def upstream(y, t, p):
    return (-p[0] * y[0] * y[0],)


def published(y, t, p):
    return (y[0], y[0] * y[0])


def reader(y, t, p, u):
    return (p[1] * u[0] * y[0],)


def reader_kept(y, t, p, u):
    return (y[0] * u[0] * p[0], u[1] * y[0] * y[0])


def exact_blocks(theta, rate=1.0):
    y0, z0, a, b = theta[0], theta[1], theta[2] ** 2, rate * theta[3]
    g = 1.0 + a * y0 * T_SPAN
    y, z = y0 / g, z0 * g ** (b / a)
    return jnp.stack([z, z * y * a, y * y * z * z], axis=-1)


def model_blocks(theta, rates=None, **kwargs):
    """The reader's state and kept quantities, ``(n_save, 3)`` or one per rate."""
    up = Block(upstream, save_hook=published, method=FP64)
    b = theta[3:] if rates is None else theta[3] * rates[:, None]
    params = {"a": theta[2:3] ** 2, "b": b}
    _, (z, q) = modax.solve(
        [up, Block(reader, reads=up, save_hook=reader_kept, method=FP64)],
        (theta[:1], theta[1:2]),
        T_SPAN,
        params,
        **TOL,
        **kwargs,
    )
    out = jnp.concatenate([z, q], axis=-1)
    return out[0] if rates is None else out


@requires_cuda
@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(jax.hessian, id="forward_over_reverse"),
        pytest.param(lambda f: jax.jacfwd(jax.jacfwd(f)), id="forward_over_forward"),
        pytest.param(
            lambda f: jax.jit(jax.hessian(modax.by_forward_mode(f))),
            id="by_forward_mode",
        ),
    ],
)
def test_hessian_through_blocks(transform):
    h = transform(lambda th: model_blocks(th, max_directions_per_thread=3))(THETA)
    # the reader integrates against the cubic through the upstream's nodes
    np.testing.assert_allclose(h, jax.hessian(exact_blocks)(THETA), atol=2e-6)


@requires_cuda
@pytest.mark.parametrize("per_thread", [1, 5])
def test_hessian_of_readers_sharing_an_upstream(per_thread):
    """The readers' rate is not a number in the upstream's row, and has no column there."""
    rates = jnp.asarray([1.0, 1.3, 0.6])

    def f(x):
        theta = jnp.concatenate([THETA[:2], x])
        return model_blocks(theta, rates, max_directions_per_thread=per_thread)

    h = jax.hessian(f)(THETA[2:])
    expected = jnp.stack(
        [
            jax.hessian(
                lambda x, r=r: exact_blocks(jnp.concatenate([THETA[:2], x]), r)
            )(THETA[2:])
            for r in rates
        ]
    )
    np.testing.assert_allclose(h, expected, atol=2e-6)
