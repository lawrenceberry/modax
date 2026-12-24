"""The HIP target (AMD GPUs through ``numba.hip``): its choice, its sweeps and its kernels.

Three kinds of check. The choice of target is plain Python and runs
anywhere. The compilation checks need ROCm's compiler and no device: a child
process names an architecture with ``MODAX_HIP_ARCH`` and takes real solves'
kernels to code objects, in double and in single precision. The last checks
run solves, and need an AMD GPU. numba-enzyme's own tests cover the sweeps'
renaming rules.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import modax
from modax import _target

ARCH = "gfx1100"


# --- the choice of target ---------------------------------------------------------------


@pytest.fixture
def machine(monkeypatch):
    """Set what is installed: ``machine(cuda=..., hip=..., nvidia=..., requested=...)``."""

    def configure(cuda: bool, hip: bool, nvidia: bool, requested: str | None = None):
        missing = [] if cuda else ["numba_cuda_mlir"]
        monkeypatch.setattr(_target, "_missing_cuda_packages", lambda: missing)
        monkeypatch.setattr(
            _target,
            "_hip_unavailable",
            lambda: None if hip else "numba-hip is not installed",
        )
        monkeypatch.setattr(_target, "_nvidia_driver", lambda: nvidia)
        if requested is None:
            monkeypatch.delenv("MODAX_TARGET", raising=False)
        else:
            monkeypatch.setenv("MODAX_TARGET", requested)
        return _target._choose()

    return configure


@pytest.mark.parametrize(
    ("cuda", "hip", "nvidia", "expected"),
    [
        (True, False, True, "cuda"),
        (True, False, False, "cuda"),  # what is installed decides, not the machine
        (True, True, True, "cuda"),
        (True, True, False, "hip"),  # both installed: the one with a driver
        (False, True, False, "hip"),
        (False, True, True, "hip"),
        (False, False, False, "cpu"),
    ],
)
def test_the_target_follows_what_is_installed(machine, cuda, hip, nvidia, expected):
    assert machine(cuda, hip, nvidia) == expected


@pytest.mark.parametrize("name", ["hip", "amd", "rocm", "HIP"])
def test_the_target_can_be_asked_for(machine, name):
    assert machine(cuda=True, hip=True, nvidia=True, requested=name) == "hip"


def test_asking_for_hip_without_it_fails(machine):
    with pytest.raises(ImportError, match="numba-hip is not installed"):
        machine(cuda=True, hip=False, nvidia=True, requested="hip")


def test_an_unknown_target_is_refused(machine):
    with pytest.raises(ValueError, match="'hip'"):
        machine(cuda=True, hip=True, nvidia=True, requested="opencl")


# --- the device library's names -----------------------------------------------------------


# --- compiling for a device that is not there -----------------------------------------------

_CASES = r"""
import json

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import os

import modax

if os.environ.get("MODAX_TEST_PRECISION") == "single":
    modax.set_precision("single")

from numba_enzyme import inkernel

from modax import Block
from modax import _jax_numba_custom_call as launches

built = []


def run(self, args, outputs):
    built.append(
        {
            "bytes": len(self.code_object(args, outputs)),
            "undefined": self.undefined_symbols(args, outputs),
            "stages": self.stages,
        }
    )


launches.HipLaunch.run = run


def lorenz(y, t, p):
    return (
        p[0] * (y[1] - y[0]),
        y[0] * (p[1] - y[2]) - y[1],
        y[0] * y[1] - p[2] * y[2],
    )


def hook(y, t, p):
    return (y[0] * y[1], t)


def decay(y, t, p):
    return (-p[0] * y[0],)


def reader(y, t, p, u):
    return (p[1] * u[0] - y[0],)


TABLE = np.linspace(1.0, 2.0, 9)


def tabulated(y, t, p):
    # an index computed from a real: what Enzyme's type analysis needs O3 for
    x = min(max(t, 0.0), 1.0) * 8.0
    i = min(int(x), 7)
    w = x - i
    rate = TABLE[i] * (1.0 - w) + TABLE[i + 1] * w
    return (-rate * p[0] * y[0], rate * (y[0] - y[1]))


y0 = jnp.ones((5, 3))
ts = jnp.linspace(0.0, 1.0, 4)
p = jnp.tile(jnp.array([10.0, 28.0, 8.0 / 3.0]), (5, 1))
up = Block(decay)
cases = {
    "tsit5": lambda: modax.solve(lorenz, y0, ts, p, method=modax.Tsit5()),
    "rodas5p": lambda: modax.solve(lorenz, y0, ts, p),
    "sparse": lambda: modax.solve(lorenz, y0, ts, p, sparsity=np.ones((3, 3), bool)),
    "auto": lambda: modax.solve(lorenz, y0, ts, p, method=modax.Auto()),
    "hook": lambda: modax.solve(lorenz, y0, ts, p, save_hook=hook),
    "table": lambda: jax.jacfwd(
        lambda q: modax.solve(tabulated, jnp.ones(2), ts, q)[0, -1]
    )(jnp.array([1.5])),
    "hessian": lambda: jax.hessian(
        lambda q: modax.solve(tabulated, jnp.ones(2), ts, q)[0, -1, 1]
    )(jnp.array([1.5])),
    "jvp": lambda: jax.jvp(
        lambda q: modax.solve(lorenz, y0, ts, q), (p,), (jnp.ones_like(p),)
    ),
    "blocks": lambda: modax.solve(
        [up, Block(reader, reads=up)],
        (jnp.ones((3, 1)), jnp.zeros((1,))),
        ts,
        jnp.array([[0.5, 2.0], [1.0, 2.0], [2.0, 2.0]]),
    ),
}
out = {"target": modax.target, "precision": modax.precision, "kernels": {}}
for name, case in cases.items():
    built.clear()
    case()
    out["kernels"][name] = list(built)
out["builds"] = sorted({record["what"] for record in inkernel.BUILDS})
print("RESULT " + json.dumps(out))
"""


def _child(source: str, **environment: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "MODAX_TARGET": "hip",
        "MODAX_HIP_ARCH": ARCH,
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        **environment,
    }
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
    )


@pytest.fixture(scope="module")
def compiler():
    """Skip where ``numba.hip`` or Enzyme's tools cannot compile for the HIP target."""
    probe = _child(
        "import modax; from numba_enzyme import inkernel; "
        "print('REASON', inkernel.unavailable())"
    )
    if probe.returncode != 0:
        pytest.skip("the HIP target does not import here (numba-hip and ROCm)")
    if "REASON None" not in probe.stdout:
        pytest.skip(f"Enzyme cannot run for the HIP target: {probe.stdout.strip()}")


@pytest.fixture(scope="module", params=["double", "single"])
def compiled(compiler, request):
    done = _child(_CASES, MODAX_TEST_PRECISION=request.param)
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("RESULT "))
    result = json.loads(line[len("RESULT ") :])
    assert result["precision"] == request.param
    return result


@pytest.mark.parametrize(
    "case",
    ["tsit5", "rodas5p", "sparse", "auto", "hook", "table", "hessian", "jvp", "blocks"],
)
def test_a_solve_compiles_to_a_code_object(compiled, case):
    """ROCm's compiler takes the kernel to a code object that leaves no symbol undefined."""
    assert compiled["target"] == "hip"
    kernels = compiled["kernels"][case]
    assert kernels, "the solve launched nothing"
    for kernel in kernels:
        assert kernel["bytes"] > 0
        assert kernel["undefined"] == []


def test_a_graph_is_one_kernel_launched_a_block_at_a_time(compiled):
    (kernel,) = compiled["kernels"]["blocks"]
    assert kernel["stages"] == [3, 3]


def test_the_sweeps_are_enzymes(compiled):
    """An implicit solve builds first-order sweeps, a differentiated one second-order sweeps too."""
    assert "first order (hip)" in compiled["builds"]
    assert "order 2 (hip)" in compiled["builds"]
    assert "retarget order 1 (hip)" in compiled["builds"]
    # a Hessian's columns take the third derivative
    assert "order 3 (hip)" in compiled["builds"]


# --- on a device ----------------------------------------------------------------------------

on_device = pytest.mark.skipif(
    modax.target != "hip" or not _target.available(),
    reason="needs the HIP target and an AMD GPU",
)


@on_device
@pytest.mark.parametrize("method", [modax.Tsit5(), modax.Rodas5P(), modax.Auto()])
def test_a_solve_matches_the_exact_solution(method):
    import jax.numpy as jnp

    def decay(y, t, p):
        return (-p[0] * y[0], p[1] * (y[0] - y[1]))

    rates = jnp.array([[0.5, 2.0], [1.0, 3.0], [2.0, 0.5]])
    ts = jnp.linspace(0.0, 2.0, 6)
    y = modax.solve(
        decay, jnp.array([1.0, 0.0]), ts, rates, method=method, rtol=1e-9, atol=1e-12
    )
    a, b = np.asarray(rates[:, :1]), np.asarray(rates[:, 1:])
    t = np.asarray(ts)[None, :]
    np.testing.assert_allclose(y[:, :, 0], np.exp(-a * t), rtol=1e-6)
    expected = b / (b - a) * (np.exp(-a * t) - np.exp(-b * t))
    np.testing.assert_allclose(y[:, :, 1], expected, rtol=1e-6, atol=1e-9)


@on_device
def test_a_derivative_matches_the_exact_one():
    import jax
    import jax.numpy as jnp

    def decay(y, t, p):
        return (-p[0] * y[0],)

    ts = jnp.linspace(0.0, 1.0, 3)

    def final(rate):
        return modax.solve(decay, jnp.ones((1,)), ts, rate, rtol=1e-9, atol=1e-12)[
            0, -1, 0
        ]

    rate = jnp.array([1.5])
    np.testing.assert_allclose(jax.jacfwd(final)(rate), [-np.exp(-1.5)], rtol=1e-6)


_SINGLE = r"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import modax

modax.set_precision("single")


def decay(y, t, p):
    return (-p[0] * y[0], p[1] * (y[0] - y[1]))


rates = jnp.array([[0.5, 2.0], [1.0, 3.0], [2.0, 0.5]])
ts = jnp.linspace(0.0, 2.0, 6)
a, b = np.asarray(rates[:, :1]), np.asarray(rates[:, 1:])
t = np.asarray(ts)[None, :]
exact = b / (b - a) * (np.exp(-a * t) - np.exp(-b * t))
for method in (modax.Tsit5(), modax.Rodas5P(), modax.Auto()):
    y = modax.solve(
        decay, jnp.array([1.0, 0.0]), ts, rates, method=method, rtol=1e-5, atol=1e-7
    )
    assert np.asarray(y).dtype == np.float32, np.asarray(y).dtype
    np.testing.assert_allclose(y[:, :, 0], np.exp(-a * t), rtol=1e-3)
    np.testing.assert_allclose(y[:, :, 1], exact, rtol=1e-3, atol=1e-5)


def final(rate):
    y = modax.solve(decay, jnp.array([1.0, 0.0]), ts, rate, rtol=1e-5, atol=1e-7)
    return y[0, -1, 0]


rate = jnp.array([1.5, 2.0])
np.testing.assert_allclose(
    jax.jacfwd(final)(rate), [-2.0 * np.exp(-3.0), 0.0], rtol=1e-3, atol=1e-6
)
np.testing.assert_allclose(
    jax.hessian(final)(rate)[0, 0], 4.0 * np.exp(-3.0), rtol=1e-2
)
print("single precision ok")
"""


@on_device
def test_single_precision_solves_and_differentiates_on_the_device():
    """In a process of its own, since the precision is set once."""
    done = subprocess.run(
        [sys.executable, "-c", _SINGLE],
        capture_output=True,
        text=True,
        env={**os.environ, "MODAX_TARGET": "hip", "JAX_PLATFORMS": "cpu"},
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-4000:]
