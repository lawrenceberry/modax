"""Solve options that are neither the tableau nor the sparsity: block width,
the ``df/dt`` stage term, and per-trajectory save times.

The linear solve is not one of them any more. It is the default dense LU, or a
sparse direct solver compiled from ``sparsity`` -- there is no third choice and
nothing to pass. ``test_sparse_direct.py`` covers the sparse path.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import modax
from modax._options import DEFAULT_TRAJECTORIES_PER_BLOCK, KernelOptions
from modax._target import TARGET, cuda

requires_cuda = pytest.mark.skipif(not cuda.is_available(), reason="CUDA required")


# Non-autonomous: dy/dt = -lam*y + forcing*t, y(0) = 0. Without the
# dt*d_i*df/dt stage correction a Rosenbrock-W method drops below order 5 here,
# so this is what checks df/dt reaches the stages.
LAMBDA = 10.0
FORCING = 5.0


def forced_decay(y, t, p):
    return (-p[0] * y[0] + p[1] * t,)


def _exact_forced(t):
    return FORCING * (LAMBDA * t - 1.0 + np.exp(-LAMBDA * t)) / LAMBDA**2


def test_trajectories_per_block():
    """A warp by default; nothing on chip bounds an explicit request."""
    assert KernelOptions().trajectories_per_block == DEFAULT_TRAJECTORIES_PER_BLOCK
    assert DEFAULT_TRAJECTORIES_PER_BLOCK == 32
    assert KernelOptions(trajectories_per_block=64).trajectories_per_block == 64
    with pytest.raises(ValueError, match="must be positive"):
        KernelOptions(trajectories_per_block=0)
    with pytest.raises(ValueError, match="must be positive"):
        modax.solve(
            forced_decay,
            np.zeros(1),
            np.linspace(0.0, 1.0, 3),
            np.ones(2),
            trajectories_per_block=0,
        )


def _stack_kernel(words: int):
    """A kernel whose lanes keep ``words`` floats in local memory, read in a scattered order."""
    from numba_cuda_mlir import types

    @cuda.jit
    def deep(out, n):
        stack = cuda.local.array(words, types.float32)
        i = cuda.grid(1)
        for j in range(words):
            stack[j] = i + j
        total = 0.0
        for j in range(n):
            total += stack[(7 * j + i) % words]
        out[i] = total

    return deep


@requires_cuda
@pytest.mark.skipif(TARGET != "cuda", reason="reads the GPU's cache and SM count")
def test_a_launch_keeps_the_resident_stacks_in_l2():
    """Lanes whose stacks would overflow L2 run in fewer blocks per SM, and the blocks that remain fit.

    A grid that fits on the GPU at once keeps every block it can hold. Pascal
    has no shared memory carveout to shrink, and runs without the cap.
    """
    from numba_cuda_mlir import types

    import modax._jax_numba_custom_call as J

    device = cuda.get_current_device()
    sms, l2 = device.MULTIPROCESSOR_COUNT, device.L2_CACHE_SIZE
    argtypes = (types.float32[::1], types.int32)
    # stacks for four and a half blocks of 32 lanes per SM in L2_FRACTION of L2
    words = int(J.L2_FRACTION * l2 / (4.5 * sms * 32)) // 4
    deep = J.compile_kernel(_stack_kernel(words), argtypes)
    allowed = J.resident_blocks(deep, 32)
    stacks = sms * 32 * J.local_bytes(deep)
    fit = int(J.L2_FRACTION * l2) // stacks
    assert allowed * stacks > l2 and 3 <= fit < allowed
    assert J.l2_resident_shared_memory(deep, 32, allowed * sms) == 0
    shared = J.l2_resident_shared_memory(deep, 32, allowed * sms + 1)
    if device.compute_capability < (7, 0):
        assert shared == 0
    else:
        assert shared > 0
        assert J.resident_blocks(deep, 32, shared) == fit

    shallow = J.compile_kernel(_stack_kernel(64), argtypes)
    assert J.l2_resident_shared_memory(shallow, 32) == 0


@requires_cuda
def test_the_time_derivative_term_reaches_the_stages():
    t_span = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    y0 = np.zeros((1, 1), dtype=np.float64)
    params = np.array([[LAMBDA, FORCING]], dtype=np.float64)
    result = np.asarray(
        modax.solve(
            forced_decay,
            y0,
            t_span,
            params,
            method=modax.Rodas5P(lu_precision="fp64"),
            rtol=1e-10,
            atol=1e-12,
            first_step=1e-4,
        )
    )[0, :, 0]
    assert np.allclose(result, _exact_forced(t_span), rtol=1e-8, atol=1e-10)


def _exact_from(t, t0):
    """The forced decay from y(t0) = 0."""
    return _exact_forced(t) - _exact_forced(t0) * np.exp(-LAMBDA * (t - t0))


# Two trajectories on grids of their own: different starts, ends and spacing.
GRIDS = np.array([np.linspace(0.0, 1.0, 11), np.linspace(0.3, 0.8, 11)])
PARAMS2 = np.array([[LAMBDA, FORCING]] * 2)


@requires_cuda
@pytest.mark.parametrize(
    "method",
    [modax.Rodas5P(lu_precision="fp64"), modax.Tsit5(), modax.Auto()],
    ids=["rodas5p", "tsit5", "auto"],
)
def test_each_trajectory_runs_on_its_own_save_times(method):
    """A row of t_span is that trajectory's start, saves and end."""
    result = np.asarray(
        modax.solve(
            forced_decay,
            np.zeros((2, 1)),
            GRIDS,
            PARAMS2,
            method=method,
            rtol=1e-10,
            atol=1e-12,
            first_step=1e-4,
        )
    )
    for row, grid in enumerate(GRIDS):
        exact = _exact_from(grid, grid[0])
        assert np.allclose(result[row, :, 0], exact, rtol=1e-7, atol=1e-9), row


@requires_cuda
def test_per_trajectory_save_times_set_the_ensemble_size():
    """With 1-D y0 and params, t_span's rows make the ensemble."""
    shared = np.asarray(
        modax.solve(
            forced_decay, np.zeros(1), GRIDS, PARAMS2[0], rtol=1e-10, atol=1e-12
        )
    )
    assert shared.shape == (2, 11, 1)
    with pytest.raises(ValueError, match="rows"):
        modax.solve(forced_decay, np.zeros((3, 1)), GRIDS, PARAMS2[0])


@requires_cuda
def test_vmap_over_t_span_gives_each_trajectory_its_grid():
    def one(grid):
        return modax.solve(
            forced_decay, np.zeros(1), grid, PARAMS2[0], rtol=1e-10, atol=1e-12
        )

    mapped = np.asarray(jax.vmap(one)(jnp.asarray(GRIDS)))[:, 0]
    direct = np.asarray(
        modax.solve(
            forced_decay, np.zeros(1), GRIDS, PARAMS2[0], rtol=1e-10, atol=1e-12
        )
    )
    np.testing.assert_array_equal(mapped, direct)
