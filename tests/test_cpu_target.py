"""The CPU target: the same lane code under plain numba.

Everything else in the suite runs on whichever target the machine has. What
is checked here is what only the CPU target does: the launch loop, the
choice of target, and what runs where Enzyme cannot. tests/test_enzyme_cpu.py
checks its derivatives.
"""

import os
import subprocess
import sys

import jax
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from modax import Rodas5P, Tsit5, _target, solve

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    _target.TARGET != "cpu", reason="checks of the CPU target"
)


def robertson(y, t, p):
    return (
        -p[0] * y[0] + p[1] * y[1] * y[2],
        p[0] * y[0] - p[1] * y[1] * y[2] - p[2] * y[1] ** 2,
        p[2] * y[1] ** 2,
    )


ROBERTSON_Y0 = np.array([[1.0, 0.0, 0.0]])
ROBERTSON_P = np.array([[0.04, 1.0e4, 3.0e7]])
ROBERTSON_T = np.array([0.0, 1.0, 1.0e2, 1.0e4])


# --- the launch --------------------------------------------------------------------------


@pytest.mark.parametrize("lu_precision", ["fp32", "fp64"])
def test_robertson_matches_radau(lu_precision):
    hist = solve(
        robertson,
        ROBERTSON_Y0,
        ROBERTSON_T,
        ROBERTSON_P,
        rtol=1e-8,
        atol=1e-10,
        method=Rodas5P(lu_precision=lu_precision),
    )
    reference = solve_ivp(
        lambda t, y: robertson(y, t, ROBERTSON_P[0]),
        (0.0, ROBERTSON_T[-1]),
        ROBERTSON_Y0[0],
        method="Radau",
        t_eval=ROBERTSON_T,
        rtol=1e-11,
        atol=1e-13,
    ).y.T
    np.testing.assert_allclose(np.asarray(hist)[0], reference, rtol=2e-6, atol=1e-10)


def decay(y, t, p):
    return (-p[0] * y[0], p[0] * y[0] - y[1])


@pytest.mark.parametrize("method", [Rodas5P(lu_precision="fp64"), Tsit5()])
def test_each_trajectory_gets_the_answer_it_gets_alone(method):
    """The kernel sees one trajectory per call; the loop must hand each its own rows."""
    rates = np.linspace(0.5, 3.0, 37)[:, None]
    y0 = np.column_stack([np.linspace(1.0, 2.0, 37), np.zeros(37)])
    times = np.array([0.0, 0.5, 1.0])
    together = np.asarray(solve(decay, y0, times, rates, method=method))
    for i in (0, 17, 36):
        alone = np.asarray(
            solve(decay, y0[i : i + 1], times, rates[i : i + 1], method=method)
        )
        np.testing.assert_array_equal(together[i], alone[0])
    np.testing.assert_allclose(
        together[:, -1, 0], y0[:, 0] * np.exp(-rates[:, 0]), rtol=1e-6
    )


def reciprocal(y, t, p):
    return (-y[0] / p[0], y[0] / p[0] - y[1])


def test_a_division_by_zero_does_not_cost_the_other_trajectories():
    """IEEE arithmetic, as on the device: an infinity the controller rejects.

    numba's default error model raises instead, and a raise inside the
    parallel loop silently ends that thread's share of the ensemble.
    """
    n = 64
    params = np.ones((n, 1))
    params[5, 0] = 0.0
    y0 = np.tile([1.0, 0.0], (n, 1))
    hist = np.asarray(
        solve(reciprocal, y0, np.array([0.0, 1.0]), params, max_steps=200)
    )
    good = np.delete(np.arange(n), 5)
    np.testing.assert_allclose(hist[good, -1, 0], np.exp(-1.0), rtol=1e-6)


# --- which target is chosen --------------------------------------------------------------


@pytest.mark.parametrize(
    "missing",
    [["numba_cuda_mlir"], ["numba_enzyme"], ["numba_cuda_mlir", "numba_enzyme"]],
)
def test_an_incomplete_cuda_stack_is_the_cpu_target(monkeypatch, missing):
    """numba-CUDA without Enzyme imports, and then fails inside the first implicit solve."""
    monkeypatch.setattr(_target, "_missing_cuda_packages", lambda: missing)
    # and no numba.hip, which would be the target before the CPU
    monkeypatch.setattr(_target, "_hip_unavailable", lambda: "not installed")
    monkeypatch.delenv("MODAX_TARGET", raising=False)
    assert _target._choose() == "cpu"
    monkeypatch.setenv("MODAX_TARGET", "cuda")
    with pytest.raises(ImportError, match=missing[-1]):
        _target._choose()


def test_the_cpu_target_can_be_forced_beside_a_complete_cuda_stack(monkeypatch):
    monkeypatch.setattr(_target, "_missing_cuda_packages", list)
    monkeypatch.setattr(_target, "_hip_unavailable", lambda: "not installed")
    monkeypatch.delenv("MODAX_TARGET", raising=False)
    assert _target._choose() == "cuda"
    monkeypatch.setenv("MODAX_TARGET", "cpu")
    assert _target._choose() == "cpu"
    monkeypatch.setenv("MODAX_TARGET", "gpu")
    with pytest.raises(ValueError, match="MODAX_TARGET"):
        _target._choose()


def test_a_cpu_stand_in_is_not_numba_cuda(monkeypatch):
    import sys
    import types

    stand_in = types.ModuleType("numba_cuda_mlir")
    stand_in.__cpu_shim__ = True
    monkeypatch.setitem(sys.modules, "numba_cuda_mlir", stand_in)
    assert "numba_cuda_mlir" in _target._missing_cuda_packages()


# --- without Enzyme ----------------------------------------------------------------------


def test_a_configured_tool_directory_must_hold_the_tools(monkeypatch, tmp_path):
    from modax import _enzyme_cpu

    monkeypatch.setenv("MODAX_ENZYME_TOOLS", str(tmp_path))
    with pytest.raises(_enzyme_cpu.EnzymeUnavailable, match="lacks opt.*Enzyme plugin"):
        _enzyme_cpu.find_tools()


_WITHOUT_ENZYME = """
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import modax
from modax import _enzyme_cpu, _target


def decay(y, t, p):
    return (-p[0] * y[0], p[0] * y[0] - y[1])


y0, times, rate = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([2.0])
assert _target.TARGET == "cpu" and _enzyme_cpu.unavailable() is not None
explicit = modax.solve(
    decay, y0, times, rate, method=modax.Tsit5(), rtol=1e-8, atol=1e-10
)
assert abs(float(np.asarray(explicit)[0, -1, 0]) - np.exp(-2.0)) < 1e-7
try:
    modax.solve(decay, y0, times, rate)
except Exception as error:
    assert "needs Enzyme on the CPU target" in str(error), error
    assert "lacks opt" in str(error), error
else:
    raise AssertionError("a stiff solve ran without Enzyme")
"""


def test_without_enzyme_an_explicit_solve_runs_and_a_stiff_one_says_why(tmp_path):
    """The import and Tsit5 need no derivative. Rodas5P's Jacobian does, and its kernel raises."""
    env = dict(
        os.environ,
        MODAX_TARGET="cpu",
        MODAX_ENZYME_TOOLS=str(tmp_path),
        JAX_PLATFORMS="cpu",
    )
    done = subprocess.run(
        [sys.executable, "-c", _WITHOUT_ENZYME],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-4000:]


# --- the graph ---------------------------------------------------------------------------


def test_a_graph_runs_its_blocks_one_after_another():
    """A reader finds its upstream's nodes complete: nothing raises a count or waits on one."""
    from modax import Block

    def upstream(y, t, p):
        return (-p[0] * y[0],)

    def reader(y, t, p, u):
        return (u[0] - y[0],)

    rates = np.array([[0.5], [1.0], [2.0]])
    times = np.linspace(0.0, 2.0, 5)
    a = Block(upstream)
    up, rd = solve(
        [a, Block(reader, reads=a)],
        (np.ones((3, 1)), np.zeros((3, 1))),
        times,
        rates,
        rtol=1e-9,
        atol=1e-12,
    )
    k = rates[:, :1]
    np.testing.assert_allclose(np.asarray(up)[..., 0], np.exp(-k * times), rtol=1e-6)
    exact = np.where(
        np.isclose(k, 1.0),
        times * np.exp(-times),
        (np.exp(-k * times) - np.exp(-times)) / np.where(k == 1.0, 1.0, 1.0 - k),
    )
    np.testing.assert_allclose(np.asarray(rd)[..., 0], exact, rtol=1e-6, atol=1e-9)
