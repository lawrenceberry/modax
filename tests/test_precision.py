"""The precision setting: double by default, single for a process that asks before its first kernel."""

import subprocess
import sys
import textwrap

import pytest

import modax
from modax import _target
from modax._target import cuda

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")

# The setting is one for the process and cannot be undone, so single precision
# runs in a process of its own.
SINGLE = textwrap.dedent(
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    import modax

    assert modax.precision == "double"
    modax.set_precision("single")
    modax.set_precision("single")  # asking again changes nothing
    assert modax.precision == "single"


    def decay(y, t, p):
        return (-p[0] * y[0], -p[1] * y[1])


    t_span = np.linspace(0.0, 2.0, 5)
    y0 = jnp.array([[1.0, 2.0]] * 4)
    rates = jnp.array([[0.5, 1.0], [1.0, 3.0], [2.0, 0.3], [4.0, 1.5]])
    exact = np.exp(-np.asarray(rates)[:, None, :] * t_span[None, :, None]) * [1.0, 2.0]
    tol = dict(rtol=1e-5, atol=1e-7)

    for method in (modax.Rodas5P(), modax.Tsit5(), modax.Auto()):
        hist = modax.solve(decay, y0, t_span, rates, method=method, **tol)
        assert hist.dtype == jnp.float32, (method, hist.dtype)
        error = np.abs(np.asarray(hist) - exact).max()
        assert error < 5e-5, (method, error)


    def final(p):
        return modax.solve(decay, y0[0], t_span, p, **tol)[0, -1]


    jacobian = jax.jacfwd(final)(rates[1])
    assert jacobian.dtype == jnp.float32, jacobian.dtype
    # d/dp_j of y_j(T) = y0_j exp(-p_j T) is -T y_j(T)
    reference = np.diag(-2.0 * exact[1, -1])
    error = np.abs(np.asarray(jacobian) - reference).max()
    assert error < 5e-5, error

    try:
        modax.set_precision("double")
    except RuntimeError:
        pass
    else:
        raise AssertionError("set_precision('double') after single did not raise")
    assert modax.precision == "single"
    print("single precision ok")
    """
)


@pytest.mark.skipif(
    _target.TARGET == "cpu" and _target.CPU_DERIVATIVES != "enzyme",
    reason="single precision on the CPU target needs Enzyme",
)
@pytest.mark.skipif(_target.TARGET == "hip", reason="the HIP target is double only")
def test_single_precision_in_a_process_of_its_own():
    done = subprocess.run(
        [sys.executable, "-c", SINGLE], capture_output=True, text=True, timeout=900
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert "single precision ok" in done.stdout


def test_the_default_is_double():
    assert modax.precision == "double"
    modax.set_precision("double")  # the precision in force: nothing to change
    assert modax.precision == "double"


def test_a_precision_is_one_of_two_names():
    with pytest.raises(ValueError, match="'double' or 'single'"):
        modax.set_precision("half")
    assert modax.precision == "double"
