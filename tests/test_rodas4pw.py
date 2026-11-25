"""Rodas4PW, with a full matrix, with part of the Jacobian left out of it, and with states that leave it at run time."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from modax import Regimes, Rodas4PW, Rodas5P, solve

jax.config.update("jax_enable_x64", True)
cuda = pytest.importorskip("numba_cuda_mlir.cuda")

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

T_SPAN = np.linspace(0.0, 4.0, 9)
N = 70  # three warps, the last one partly empty
REGIME = 2  # the parameter column the kernel writes the warp's word to
REFERENCE = dict(rtol=1e-11, atol=1e-13, method=Rodas5P(lu_precision="fp64"))
TOL = dict(rtol=1e-8, atol=1e-10, method=Rodas4PW(lu_precision="fp64"))
PATTERN = np.array([[1, 0, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)
# without the rows and columns of the two states that are not stiff
STIFF_ONLY = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)


def rhs(y, t, p):
    """A stiff relaxation driving two slow states, the last of which stiffens as ``p[1] t^6``."""
    return (
        -p[0] * (y[0] - math.cos(t)),
        y[0] - y[1] + 0.1 * y[2],
        y[1] - 0.5 * y[2] - p[1] * t**6 * y[2],
    )


def always(y, t, p):
    return 1.0


Y0 = jnp.asarray(np.linspace(0.2, 1.0, N)[:, None] * np.array([1.0, -0.5, 0.3]))


def params(late: float):
    return jnp.asarray(
        np.stack([np.linspace(200.0, 3000.0, N), np.full(N, late), np.zeros(N)], axis=1)
    )


def test_rodas4pw_matches_rodas5p():
    p = params(0.0)
    reference = np.asarray(solve(rhs, Y0, T_SPAN, p, **REFERENCE))
    for pattern in (None, PATTERN):
        out = np.asarray(solve(rhs, Y0, T_SPAN, p, sparsity=pattern, **TOL))
        assert np.abs(out - reference).max() < 1e-6


def test_rodas4pw_keeps_its_accuracy_with_part_of_the_jacobian():
    p = params(0.0)
    reference = np.asarray(solve(rhs, Y0, T_SPAN, p, **REFERENCE))
    out, stats = solve(
        rhs, Y0, T_SPAN, p, sparsity=STIFF_ONLY, return_stats=True, **TOL
    )
    full, full_stats = solve(
        rhs, Y0, T_SPAN, p, sparsity=PATTERN, return_stats=True, **TOL
    )
    assert np.abs(np.asarray(out) - reference).max() < 1e-6
    # the slow states are far from the explicit stages' stability bound: the step count hardly moves
    assert int(np.max(stats["accepted_steps"])) < 2 * int(
        np.max(full_stats["accepted_steps"])
    )


def test_explicit_states_leave_the_matrix():
    p = params(0.0)
    reference = np.asarray(solve(rhs, Y0, T_SPAN, p, **REFERENCE))
    regimes = Regimes(REGIME, always, ((),), explicit=((1, 2),))
    out = np.asarray(
        solve(rhs, Y0, T_SPAN, p, sparsity=PATTERN, regimes=regimes, **TOL)
    )
    assert np.abs(out - reference).max() < 1e-6


def test_the_kernel_takes_stiff_states_back_into_the_matrix():
    # The last state is stiff from t ~ 1.5 on: p[1] t^6 passes a few hundred there. The kernel's test
    # is Auto's: it sees a step held at the explicit stages' stability bound, which is where a loose
    # tolerance leaves it. (At rtol = 1e-8 the explicit stages are held by their accuracy first, a tenth
    # of the way to the bound, and the test does not fire.)
    p = params(40.0)
    loose = dict(rtol=1e-4, atol=1e-6)
    reference = np.asarray(solve(rhs, Y0, T_SPAN, p, **REFERENCE))
    regimes = {
        "plain": None,
        "judged": Regimes(REGIME, always, ((),), explicit=((1, 2),), detect=(True,)),
        # left out for good, the explicit stages are bound by stability: hundreds of times the steps
        "forced": Regimes(REGIME, always, ((),), explicit=((1, 2),)),
    }
    for method in (Rodas4PW(lu_precision="fp64"), Rodas5P(lu_precision="fp64")):
        steps = {}
        for name, regime in regimes.items():
            out, stats = solve(
                rhs,
                Y0,
                T_SPAN,
                p,
                sparsity=PATTERN,
                regimes=regime,
                return_stats=True,
                max_steps=400000,
                method=method,
                **loose,
            )
            assert np.abs(np.asarray(out) - reference).max() < 1e-3
            steps[name] = int(np.max(stats["accepted_steps"]))
        assert steps["judged"] < 5 * steps["plain"]
        assert steps["forced"] > 20 * steps["judged"]


def test_an_explicit_bit_needs_states_to_judge():
    with pytest.raises(ValueError, match="no explicit states"):
        Regimes(REGIME, always, ((0,),), detect=(True,))
    with pytest.raises(ValueError, match="both holds"):
        Regimes(REGIME, always, ((0,),), explicit=((0,),))
