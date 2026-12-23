"""The HIP target (AMD GPUs through ``numba.hip``): its choice, its sweeps and its kernels.

Three kinds of check. The choice of target and the renaming rules of
:mod:`modax._enzyme_hip` are plain Python and run anywhere. The compilation
checks need ROCm's compiler and no device: a child process names an
architecture with ``MODAX_HIP_ARCH`` and takes real solves' kernels to code
objects. The last check runs a solve, and needs an AMD GPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import modax
from modax import _enzyme_hip, _target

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


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        ("NUMBA_HIP__ZL3sind", "sin"),
        ("NUMBA_HIP__ZL3powdd", "pow"),
        ("NUMBA_HIP__ZL5atan2dd", "atan2"),
        ("NUMBA_HIP__ZL3sinf", None),  # the float32 overload
        ("NUMBA_HIP__ZL5ldexpdi", None),  # an integer argument
        ("NUMBA_HIP__Z25NUMBA_HIP_GET_global_id_xv", None),
        ("sin", None),
    ],
)
def test_device_library_maths_gets_its_libm_name(symbol, name):
    assert _enzyme_hip._libm_name(symbol) == name


@pytest.mark.parametrize(
    ("symbol", "arguments", "name"),
    [
        ("cos", 1, "NUMBA_HIP__ZL3cosd"),
        ("pow", 2, "NUMBA_HIP__ZL3powdd"),
        ("llvm.cos.f64", 1, "NUMBA_HIP__ZL3cosd"),
        ("llvm.pow.f64", 2, "NUMBA_HIP__ZL3powdd"),
        ("llvm.fabs.f64", 1, None),  # an instruction on the device
        ("llvm.sqrt.f64", 1, None),
        ("llvm.memset.p0i8.i64", 4, None),
        ("__enzyme_fwddiff", 1, None),
    ],
)
def test_a_sweep_calls_the_device_library(symbol, arguments, name):
    assert _enzyme_hip._device_name(symbol, arguments) == name


def test_two_spellings_of_a_function_become_one_declaration():
    text = textwrap.dedent(
        """\
        define double @f(double %x) {
          %a = call double @sin(double %x)
          %b = call double @llvm.sin.f64(double %a)
          ret double %b
        }
        declare double @sin(double)
        declare double @llvm.sin.f64(double) #0
        """
    )
    name = "NUMBA_HIP__ZL3sind"
    out = _enzyme_hip._to_device_library(text, {"sin": name, "llvm.sin.f64": name})
    assert out.count(f"call double @{name}(") == 2
    assert out.count("declare") == 1 and "llvm.sin" not in out


def test_the_differentiated_function_returns_into_real_storage():
    """numba returns through its first argument, and a function returning ``None`` stores a null there.

    The driver once passed a null pointer for it. That store was then a write
    to address zero, the device's compiler took the code for unreachable, and
    the first sweeps on an MI300X hung or rejected every step.
    """
    driver = _enzyme_hip._first_driver("f", "entry")
    call = driver[driver.index("@__enzyme_fwddiff(i8* bitcast") :]
    first = call.split("\n")[1].strip()
    assert first == "i32 %con, i8* %slot,"
    assert "%returned = alloca i8*" in driver


def _reads_typed_pointers() -> bool:
    import llvmlite

    return llvmlite.__version__.startswith("0.44.")


@pytest.mark.skipif(
    not _reads_typed_pointers(), reason="needs llvmlite 0.44, as the sweeps do"
)
def test_allocas_move_to_the_stack_address_space():
    text = textwrap.dedent(
        """\
        define double @f(double %x) {
        entry:
          %a = alloca [2 x double], align 8
          %0 = alloca double, align 8
          %"b'ipa" = alloca double, align 8
          store double %x, double* %0, align 8
          %y = load double, double* %0, align 8
          ret double %y
        }
        """
    )
    out = _enzyme_hip._stack_allocas(text)
    assert out.count("addrspace(5)\n") == 3
    assert '%0 = addrspacecast double addrspace(5)* %"modax.stack.0" to double*' in out
    assert '%"modax.stack.b\'ipa" = alloca double, align 8, addrspace(5)' in out
    import llvmlite.binding as llvm

    # the casts stand where the allocas did, so the numbering still holds
    llvm.parse_assembly(out).verify()


# --- compiling for a device that is not there -----------------------------------------------

_CASES = r"""
import json

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import modax
from modax import Block, _enzyme_hip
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
out = {"target": modax.target, "kernels": {}}
for name, case in cases.items():
    built.clear()
    case()
    out["kernels"][name] = list(built)
out["builds"] = sorted({record["what"] for record in _enzyme_hip.BUILDS})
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
        "from modax import _enzyme_hip; print('REASON', _enzyme_hip.unavailable())"
    )
    if probe.returncode != 0:
        pytest.skip("the HIP target does not import here (numba-hip and ROCm)")
    if "REASON None" not in probe.stdout:
        pytest.skip(f"Enzyme cannot run for the HIP target: {probe.stdout.strip()}")


@pytest.fixture(scope="module")
def compiled(compiler):
    done = _child(_CASES)
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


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
    assert "second order (hip)" in compiled["builds"]
    assert "retarget first order (hip)" in compiled["builds"]
    # a Hessian's columns take the third derivative
    assert "third order (hip)" in compiled["builds"]


def test_single_precision_is_refused(compiler):
    done = _child("import modax; modax.set_precision('single')")
    assert done.returncode != 0
    assert "single precision is not implemented on the HIP target" in done.stderr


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
