"""Compiling for Pascal GPUs (compute capability 6.x), such as the P100.

PTX has no ``nanosleep`` below sm_70, so a kernel that calls it does not link
for Pascal. The only caller is a reader's wait for its upstreams' nodes in a
launch of several blocks, and below 7.0 that wait reads the count again at
once (``_generated._waits``). The first group of tests checks the choice with
the GPU query mocked and needs no GPU. The second compiles and links real
kernels for a pretended sm_60 device, so it needs some GPU and a toolkit that
knows Pascal: CUDA 13 dropped every architecture before Turing. The last
solves on Pascal itself and is skipped everywhere else.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from modax._target import TARGET

if TARGET != "cuda":
    pytest.skip(
        "the CUDA compile target: nothing here applies to the CPU one",
        allow_module_level=True,
    )

from numba_cuda_mlir import cuda, tools, types  # noqa: E402

from modax import _generated as generated  # noqa: E402
from modax import _jax_numba_custom_call as bridge  # noqa: E402
from modax import _sensitivity  # noqa: E402

PASCAL = [(6, 0), (6, 1), (6, 2)]
LATER = [(7, 0), (7, 5), (8, 9), (9, 0), (12, 0)]


@pytest.fixture
def device(monkeypatch):
    """Pretend the GPU has a given compute capability, without querying it."""

    monkeypatch.delenv("NUMBA_ENZYME_CUDA_CC", raising=False)
    query = Mock(return_value=(6, 0))
    monkeypatch.setattr(tools, "get_gpu_compute_capability", query)
    bridge.compile_target.cache_clear()
    yield query
    bridge.compile_target.cache_clear()


@pytest.mark.parametrize("capability", PASCAL)
def test_pascal_is_its_own_target_and_cannot_sleep(device, capability):
    device.return_value = capability
    assert bridge.compile_target() == capability
    assert not generated._can_sleep()


@pytest.mark.parametrize("capability", LATER)
def test_later_gpus_sleep(device, capability):
    device.return_value = capability
    assert generated._can_sleep()


def test_an_explicit_pascal_target_cannot_sleep(device, monkeypatch):
    device.return_value = (8, 9)
    monkeypatch.setenv("NUMBA_ENZYME_CUDA_CC", "6.0")
    assert not generated._can_sleep()


def test_the_waits_are_built_once_per_choice():
    assert generated._waits(False) is generated._waits(False)
    assert generated._waits(False) is not generated._waits(True)


# --- compiling for a pretended Pascal device ---------------------------------
def _toolkit_knows_pascal():
    if not cuda.is_available():
        return False
    from cuda.bindings import nvjitlink

    return nvjitlink.version() < (13, 0)


requires_a_pascal_toolkit = pytest.mark.skipif(
    not _toolkit_knows_pascal(),
    reason="needs a CUDA GPU (any) and a CUDA 12 toolkit",
)


@pytest.fixture
def pretend_pascal(monkeypatch):
    """Make numba-cuda-mlir believe the GPU is sm_60 for this test only.

    Compiling a kernel initialises the driver, so a GPU is needed, but its
    linked cubin is never loaded: a newer GPU would refuse it.
    """

    monkeypatch.delenv("NUMBA_ENZYME_CUDA_CC", raising=False)
    tools.get_gpu_compute_capability(tuple)  # cache the real one first
    monkeypatch.setattr(tools, "_cached_cc", (6, 0))
    bridge.compile_target.cache_clear()
    _sensitivity.clear_caches()
    yield
    bridge.compile_target.cache_clear()
    _sensitivity.clear_caches()


def _waiting_kernel(sleeps):
    """A kernel of the two waits and nothing else, called as a reader's lane calls them."""

    wait_for_one, wait_for_nodes = generated._waits(sleeps)

    def kernel(progress, table, rows, seen):
        i = cuda.grid(1)
        if i < rows.shape[0]:
            seen[i, 0] = wait_for_one(progress, table, rows[i, 0], 0.5, seen[i, 0])
            wait_for_nodes(progress, table, rows[i], 0.5, seen[i])

    argtypes = (
        types.int32[::1],
        types.float64[:, :, ::1],
        types.int64[:, ::1],
        types.int64[:, ::1],
    )
    return cuda.jit(kernel), argtypes


@requires_a_pascal_toolkit
def test_the_waits_link_for_pascal(pretend_pascal):
    kernel, argtypes = _waiting_kernel(generated._can_sleep())
    cres = bridge.target_kernel(kernel).compile(argtypes).cres
    assert cres.metadata["cubin"]


@requires_a_pascal_toolkit
def test_a_sleeping_wait_does_not_link_for_pascal(pretend_pascal):
    """The fault the other wait avoids, so the test above is not vacuous."""

    kernel, argtypes = _waiting_kernel(True)
    with pytest.raises(Exception, match="nanosleep"):
        kernel.compile(argtypes)


def decay(y, t, p):
    return (-p[0] * y[0] + p[1] * y[1], p[0] * y[0] - p[1] * y[1])


@requires_a_pascal_toolkit
@pytest.mark.parametrize("with_sensitivities", [False, True])
def test_rodas5p_links_for_pascal(pretend_pascal, with_sensitivities):
    """The kernel, its Enzyme Jacobian and its hook compile and link for 6.0."""

    from modax._generated import System, make_generated_kernel
    from modax._numba_common import solver_argtypes
    from modax._options import KernelOptions

    spec = _sensitivity.SensitivitySpec(2, 2, n_dirs=1) if with_sensitivities else None
    system = System(decay, 2, hook=lambda y, t, p: (y[0] + y[1],), n_hook=1)
    row = 2 if spec is None else spec.row_width  # the parameters, then dp
    kernel, _ = make_generated_kernel(system, row, KernelOptions(spec=spec))
    cres = bridge.target_kernel(kernel).compile(solver_argtypes()).cres
    assert cres.metadata["cubin"]


# --- on Pascal itself --------------------------------------------------------
def _on_pascal():
    return cuda.is_available() and tools.get_gpu_compute_capability(tuple) < (7, 0)


@pytest.mark.skipif(not _on_pascal(), reason="needs a Pascal GPU")
def test_a_reader_waits_for_its_upstream_on_pascal():
    """Two blocks in one launch, the second reading the first, against closed forms."""

    import jax
    import jax.numpy as jnp

    from modax import Block, solve

    jax.config.update("jax_enable_x64", True)

    def source(y, t, p):
        return (-p[0] * y[0],)

    def reader(y, t, p, u):
        return (u[0] - p[1] * y[0],)

    k, m = 0.7, 1.9
    t_span = jnp.linspace(0.0, 2.0, 9)
    up = Block(source)
    a, b = solve(
        [up, Block(reader, reads=up)],
        (jnp.asarray([[1.5]]), jnp.asarray([0.0])),
        t_span,
        jnp.asarray([k, m]),
        rtol=1e-9,
        atol=1e-12,
    )
    t = np.asarray(t_span)
    a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
    np.testing.assert_allclose(a, 1.5 * np.exp(-k * t), rtol=1e-6)
    exact = 1.5 * (np.exp(-k * t) - np.exp(-m * t)) / (m - k)
    np.testing.assert_allclose(b, exact, rtol=1e-5, atol=1e-8)
