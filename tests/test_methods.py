"""One system stepped by each method: Rodas5P, Tsit5 and the stiffness switch."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import modax
from modax import Auto, Rodas5P, Tsit5

jax.config.update("jax_enable_x64", True)
cuda = pytest.importorskip("numba_cuda_mlir.cuda")

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

T_SPAN = np.linspace(0.0, 3.0, 7)
SOLVE_TOL = dict(rtol=1e-9, atol=1e-11, method=Rodas5P(lu_precision="fp64"))


def joint(y, t, p):
    """A forced decay, a stiff follower of it and a follower of both."""
    return (
        -p[0] * y[0] + math.cos(t),
        -p[1] * (y[1] - math.sin(y[0])) + y[0] * t,
        -p[2] * (y[2] - y[1]) + math.sin(y[0]),
    )


Y0 = jnp.array([[0.3, 0.1, -0.2], [1.0, -0.5, 0.4]])
P = jnp.array([[1.0, 25.0, 40.0], [0.5, 50.0, 10.0]])


@pytest.fixture(scope="module")
def reference():
    return np.asarray(modax.solve(joint, Y0, T_SPAN, P, **SOLVE_TOL))


@pytest.mark.parametrize("method", [Tsit5(), Auto()], ids=["tsit5", "auto"])
def test_the_methods_agree(method, reference):
    hist = np.asarray(
        modax.solve(joint, Y0, T_SPAN, P, method=method, rtol=1e-9, atol=1e-11)
    )
    assert np.abs(hist - reference).max() < 1e-7


def test_rodas5P_steps_its_stages_in_a_loop_as_unrolled(reference):
    looped = modax.solve(
        joint,
        Y0,
        T_SPAN,
        P,
        rtol=1e-9,
        atol=1e-11,
        method=Rodas5P(lu_precision="fp64", stage_loop=True),
    )
    np.testing.assert_allclose(np.asarray(looped), reference, rtol=1e-12, atol=1e-14)


def test_rodas5P_fuses_its_stages_as_unrolled(reference):
    fused = modax.solve(
        joint,
        Y0,
        T_SPAN,
        P,
        rtol=1e-9,
        atol=1e-11,
        method=Rodas5P(lu_precision="fp64", fuse_stages=True),
    )
    np.testing.assert_allclose(np.asarray(fused), reference, rtol=1e-12, atol=1e-14)


def stiffening(y, t, p):
    """``y' = -lambda(t) (y - cos t) - sin t``: relaxation onto cos t at a rate growing from 1 to 1e5."""
    lam = math.exp(p[0] * t)
    return (-lam * (y[0] - math.cos(t)) - math.sin(t),)


STIFF_T = np.linspace(0.0, 4.0, 9)
STIFF_P = jnp.array([[math.log(1.0e5) / 4.0]] * 32)
STIFF_Y0 = jnp.array([[1.0]] * 32)


def test_auto_switches_to_rodas_where_the_problem_turns_stiff():
    exact = np.cos(STIFF_T)
    kw = dict(rtol=1e-6, atol=1e-9, return_stats=True)
    auto, auto_stats = modax.solve(
        stiffening, STIFF_Y0, STIFF_T, STIFF_P, method=Auto(), **kw
    )
    explicit, explicit_stats = modax.solve(
        stiffening, STIFF_Y0, STIFF_T, STIFF_P, method=Tsit5(), **kw
    )
    implicit, implicit_stats = modax.solve(
        stiffening, STIFF_Y0, STIFF_T, STIFF_P, method=Rodas5P(), **kw
    )
    for hist in (auto, explicit, implicit):
        assert np.abs(np.asarray(hist)[:, :, 0] - exact).max() < 1e-4
    steps = {
        name: int(np.asarray(stats["accepted_steps"]).max())
        for name, stats in (
            ("auto", auto_stats),
            ("tsit5", explicit_stats),
            ("rodas", implicit_stats),
        )
    }
    # Tsit5 by itself is held to h |lambda| < 3.5 once lambda grows; Auto is not
    assert steps["auto"] < steps["tsit5"] / 5, steps


def test_auto_refuses_sensitivities():
    def at(p):
        return modax.solve(joint, Y0, T_SPAN, p, method=Auto(), rtol=1e-9, atol=1e-11)

    with pytest.raises(NotImplementedError, match="explicit"):
        jax.jvp(at, (P,), (jnp.ones_like(P),))


def test_a_method_is_checked():
    with pytest.raises(TypeError):
        modax.solve(joint, Y0, T_SPAN, P, method="tsit5")
    with pytest.raises(TypeError):
        Auto(Rodas5P(), Tsit5())


def decay(y, t, p):
    return (-p[0] * y[0], -p[1] * y[1])


DECAY_Y0 = jnp.array([[1.0, 2.0]] * 32)
DECAY_P = jnp.array([[1.0, 3.0]] * 32)


def test_the_method_carries_its_own_options():
    """``modax.solve`` passes each method's options through to its solver."""
    pattern = np.eye(2, dtype=bool)
    rodas = {
        ordering: np.asarray(
            modax.solve(
                decay,
                DECAY_Y0,
                T_SPAN,
                DECAY_P,
                method=Rodas5P(lu_precision="fp64", ordering=ordering),
                sparsity=pattern,
                rtol=1e-9,
                atol=1e-11,
            )
        )
        for ordering in ("amd", "natural")
    }
    exact = np.exp(-np.outer(T_SPAN, [1.0, 3.0])) * [1.0, 2.0]
    for hist in rodas.values():
        assert np.abs(hist - exact).max() < 1e-7
    tsit = np.asarray(
        modax.solve(
            decay, DECAY_Y0, T_SPAN, DECAY_P, method=Tsit5(), rtol=1e-9, atol=1e-11
        )
    )
    assert np.abs(tsit - exact).max() < 1e-7


def test_a_plain_tsit5_solve_ignores_sparsity():
    kw = dict(method=Tsit5(), rtol=1e-9, atol=1e-11)
    plain = np.asarray(modax.solve(decay, DECAY_Y0, T_SPAN, DECAY_P, **kw))
    with_pattern = modax.solve(
        decay, DECAY_Y0, T_SPAN, DECAY_P, sparsity=np.eye(2), **kw
    )
    np.testing.assert_array_equal(plain, np.asarray(with_pattern))


@pytest.mark.parametrize(
    "launch",
    [
        dict(save_hook=lambda y, t, p: (y[0],)),
        dict(trajectories_per_block=8),
        dict(max_registers=64),
        dict(cache=True),
    ],
    ids=["save_hook", "trajectories_per_block", "max_registers", "cache"],
)
def test_a_plain_tsit5_solve_stays_on_its_kernel(launch):
    """Launch options do not move a plain Tsit5 solve: its steps are unchanged."""
    kw = dict(method=Tsit5(), rtol=1e-9, atol=1e-11, return_stats=True)
    hist, stats = modax.solve(decay, DECAY_Y0, T_SPAN, DECAY_P, **kw)
    out = modax.solve(decay, DECAY_Y0, T_SPAN, DECAY_P, **kw, **launch)
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(hist))
    np.testing.assert_array_equal(
        np.asarray(out[-1]["accepted_steps"]), np.asarray(stats["accepted_steps"])
    )
    if "save_hook" in launch:
        np.testing.assert_array_equal(
            np.asarray(out[1])[..., 0], np.asarray(hist)[..., 0]
        )


def test_method_options_are_checked():
    with pytest.raises(ValueError, match="ordering"):
        Rodas5P(ordering="metis")


def test_a_repeated_plain_auto_solve_reuses_its_system():
    """The generated kernel's system is cached, so the kernel is compiled once."""
    from modax._solve import _system

    kw = dict(method=Auto(), rtol=1e-6, atol=1e-9)
    modax.solve(decay, DECAY_Y0, T_SPAN, DECAY_P, **kw)
    before = _system.cache_info()
    modax.solve(decay, DECAY_Y0, T_SPAN, DECAY_P, **kw)
    after = _system.cache_info()
    assert after.hits == before.hits + 1 and after.misses == before.misses
