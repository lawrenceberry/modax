"""A block whose trajectories hold some states still, against the same block stepped in full."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from modax import Block, Hierarchy, Regimes, Rodas5P, solve

jax.config.update("jax_enable_x64", True)
cuda = pytest.importorskip("numba_cuda_mlir.cuda")

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

T_SPAN = np.linspace(0.0, 4.0, 9)
# The switch is a discontinuity each solve steps across at its own tolerance,
# and the two kernels round differently: they agree to the tolerance, not to
# rounding.
TOL = dict(rtol=1e-10, atol=1e-12, method=Rodas5P(lu_precision="fp64"))
N = 70  # three warps, the last one partly empty
REGIME = 2  # the parameter column the kernel writes the warp's word to
PATTERN = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=bool)


# ``0.5 + 0.5 sign(t - p[0])`` is 1 from the trajectory's own switch time
# ``p[0]`` on and 0 before.


def full(y, t, p):
    """Two states that freeze at the switch and one that then stops reading them."""
    on = 0.5 - 0.5 * math.copysign(1.0, t - p[0])
    return (
        on * (-3.0 * (y[0] - y[1])),
        -p[1] * y[1] + on * y[0] + math.cos(t),
        on * (y[1] - 2.0 * y[2]),
    )


def wish(y, t, p):
    return 0.5 + 0.5 * math.copysign(1.0, t - p[0])


def driver(y, t, p):
    return (-0.5 * y[0] + math.sin(t),)


def full_reading(y, t, p, q):
    on = 0.5 - 0.5 * math.copysign(1.0, t - p[0])
    return (
        on * (-3.0 * (y[0] - y[1])),
        -p[1] * (y[1] - q[0]) + on * y[0],
        on * (y[1] - 2.0 * y[2]),
    )


def wish_reading(y, t, p, q):
    return 0.5 + 0.5 * math.copysign(1.0, t - p[0])


Y0 = jnp.asarray(np.linspace(0.2, 1.0, N)[:, None] * np.array([1.0, -0.5, 0.3]))
# Switch times spread over the span, and some past its end: a warp takes the
# regime only once its last trajectory has switched.
P = jnp.asarray(
    np.stack(
        [np.linspace(0.5, 5.0, N)[::-1], np.linspace(1.0, 30.0, N), np.zeros(N)],
        axis=1,
    )
)


def test_the_masked_step_matches_the_full_one():
    plain = Block(full, 3, sparsity=PATTERN)
    masking = Block(full, 3, sparsity=PATTERN, regimes=Regimes(REGIME, wish, ((0, 2),)))
    whole = np.asarray(solve(plain, Y0, T_SPAN, P, **TOL))
    masked = np.asarray(solve(masking, Y0, T_SPAN, P, **TOL))
    assert np.abs(masked - whole).max() < 1e-8


def test_a_block_that_reads_another_takes_regimes():
    def hierarchy(regimes):
        upstream = Block(driver, 1, name="driver")
        return Hierarchy(
            Block(
                full_reading,
                3,
                reads=(upstream,),
                sparsity=PATTERN,
                regimes=regimes,
                name="main",
            )
        )

    y0 = jnp.concatenate([jnp.full((N, 1), 0.1), Y0], axis=1)
    whole = np.asarray(solve(hierarchy(None), y0, T_SPAN, P, **TOL))
    masked = np.asarray(
        solve(hierarchy(Regimes(REGIME, wish_reading, ((0, 2),))), y0, T_SPAN, P, **TOL)
    )
    assert np.abs(masked - whole).max() < 1e-8


def test_a_word_names_only_the_approximations_there_are():
    with pytest.raises(ValueError, match="no approximation has"):
        Regimes(REGIME, wish, ((0, 2),), words=(0, 2))
    with pytest.raises(ValueError, match="one to four"):
        Regimes(REGIME, wish, ())
